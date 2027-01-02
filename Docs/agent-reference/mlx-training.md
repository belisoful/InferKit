<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX on-device training and fine-tuning

## The training engine

An app trains through one interface in both languages: the core's `NFKTraining*` types (plain Objective-C, no
MLX) and `NFKMLXTrainingEngine`, which adopts `NFKTrainingEngine`. The engine lists its recipes from
`NFKMLXTrainingEngine.runners`; a recipe joins by adopting the internal `NFKMLXTrainingRunner`:

1. `recipe` describes the ports, the settings (`NFKModelOption`, defaults from the reference's recipe), the
   output kind, and whether the steps extend. Steps extend only under a schedule that does not read the step
   count.
2. `memoryEstimate(for:settings:)` answers a recorded peak as `measured`, one derived from recorded peaks as
   `approximate`, and nothing where neither exists.
3. `run(_:)` calls `prepareItems`, then `load`, then `train(_:save:body:)`. The order keeps the encoders and the
   trained network out of memory together: what `prepareItems` loaded is released before `load` runs.
   `body` is the model's own `fineTune`, with the checkpoint and the observer passed on.

What the engine owns, so that no recipe repeats it:

- **Exact resume.** A checkpoint holds the trainable parameters and running statistics, the optimizer's state,
  and the run's random state. The item order is a function of the seed and the batch index
  (`NFKMLXTrainingOrder`). A recipe that splits its own key per batch takes it from `NFKMLXStepKeys`, which
  answers by index; a key split serially inside the `arrays` closure repeats the first steps' draws after a
  resume. `NFKMLXTrainingEngineTests` compares a stopped and resumed run with an uninterrupted one, bit for
  bit, over a network with dropout.
  A recipe's own test calls `assertAResumedRunContinuesTheDraws` (`NFKMLXTrainingResumeSupport.swift`), which
  makes the same comparison through the recipe's `fineTune`. A test over a network larger than a layer or two runs it
  under `Device.withDefaultDevice(.cpu)`, since GPU steps do not repeat bit for bit.
- **The hooks.** `NFKMLXTrainingCheckpoint.Hooks` replaces the two fixed files with the engine's directories. A
  hooked checkpoint is written after the observer sees the step, and again at the run's last step. It holds
  neither a loss scale, nor a partly accumulated gradient, nor an `NFKMLXCarriedState`, so the trainer refuses it with
  float16, a grouping rule, or a recipe that carries state. A recipe that needs one adds that state first.
- **One run at a time.** The cache policy is the process's own setting, so every engine shares one queue.
- **The buffer cache.** The engine holds it at zero for the whole run. The trainer's own policy covers its steps
  alone, and Stable Diffusion's autoencoder filled the cache while it read the images: at 768 pixels the process
  peaked at 13.99 GB, and at 5.61 GB with the cache off.
- **Memory estimates.** Take the kernel's `ledger_phys_footprint_peak`, since a footprint sampled once a second
  misses short peaks, and MLX's `peakMemory`, and state the greater. The footprint came out below MLX's peak in all
  four Stable Diffusion runs. `NFKMLXTrainingMemoryRecord` holds two recorded resolutions, answers `approximate`
  between them, and nothing past the larger.
- **The thread.** mlx differentiates recursively, and a dispatch thread's stack is 512 KB. A run gets a thread
  with 16 MB.
- **A failed evaluation.** Its loss reads as zero. The observer reads `NFKMLXErrorScope.hasFailed` before it
  reports a step or allows a checkpoint.
- **Images.** `NFKMLXTrainingImageFit` picks an image's size from the resolution's area and the recipe's
  `imageSideMultiple`, and cuts a stated strip rather than stretching. `NFKMLXTrainingGroupedOrder` batches one
  size at a time; its last batch of a size is smaller, so no image is read twice in an epoch. An image recipe
  answers `imageSideMultiple`, and the engine's `imageFit` then tells an app the same fit the run uses. The sizes
  and the batches by size are the engine's own. diffusers' Stable Diffusion trainer cuts squares, and the recipe's
  measured parity covers its training step on given latents, not the choice of sizes.
- **Half precision.** The trainer converts a float32 network for the run and keeps the float32 weights to
  restore, so its run holds one and a half times the frozen weights: 7.07 GB over a few steps of Stable Diffusion
  1.5 at 512 pixels, where float32 takes 5.21 GB. A runner that writes adapters alone converts the frozen network
  itself, one layer at a time (`NFKMLXStableDiffusionTrainingRunner.halve`), and trains the same numbers in 3.90 GB.
- **A few steps understate a run's memory.** Over 200 steps the Stable Diffusion 1.5 adapters peak at 6.22 GB at 512
  pixels and 6.29 GB at 768 in float32, and at 4.23 GB and 4.81 GB in half precision. The recipe's estimate states
  those. The memory in use stays level from step 25 on. A stated figure is the larger of the process's footprint and
  MLX's own peak, rounded up.
- **Half-precision steps are slower.** They take 1.4 to 1.5 times as long as float32's on an M1 Max (2.1 s and 1.5 s at
  512 pixels, 8.5 s and 5.7 s at 768). The cause is not known.
- **Text length and memory.** The ModernBERT recipe cuts a pair to 512 tokens by default, where the reference reads 8,192:
  8 pairs of 512 tokens peak at 10.42 GB, and 8 pairs of 2,048 tokens pass 27 GB within the first steps. One pair of 2,048
  tokens takes 9.95 GB, two take 17.78 GB, and two with recomputed blocks 4.89 GB for steps a quarter longer. The direct call
  (`NFKMLXModernBERTFineTuneOptions`) keeps the reference's 8,192.
- **Resuming, and what repeats.** MLX's backward for an indexed read and for a strided view is a scatter-add, which the
  GPU commits in no fixed order, so a gradient through a repeated token's embedding or an overlapping pooling differs
  in its last digit from run to run. Two uninterrupted runs then differ, and a test that compares a resumed run's
  weights with a whole run's fails without a fault in resuming. `assertRestoringIsExact` compares a checkpoint with
  what a fresh network and optimizer hold after restoring it, byte for byte, and `assertResumingContinues` compares
  the first loss, the rates, and which modules change; both are in `NFKMLXTrainingRestoreProbe.swift`. A recipe that
  can train its heads alone keeps the comparison of finished runs over those.
- **What recipes share.** `NFKMLXTrainingRecipeSupport.swift` describes the settings nearly every run takes, and finds
  the weights file of a model whose release is one file, given as the file or its folder.
- **Encoders that load in stages.** A pipeline built for its conditions alone loads each encoder once per call, which is
  once per item here. The TripoSG and MIDI-3D runners build it staged and then hold its stages
  (`staging.setResident(true, releasing: [])`), so an encoder loads at the first item and stays until the items are done.
  Building it resident would load the transformer too.
- **Items.** The encoded items sit in the temporary directory, one file each, and go when the run ends. A recipe whose
  items are a few words each reads them into memory with `readItems`, since a lexicon would write over 100,000 files.
  `NFKMLXError.trainingDataMismatch` thrown while an item is read becomes the unusable-item error with its index.

## Customization is part of parity

A model is at parity when its inference matches the reference and its customization path is shipped
end to end, or ruled out in writing. Inference parity alone is half of done. The rule exists because
the alternative was measured. When the rule was written, four of roughly a hundred shipped models
exposed a trainable network, and the rest captured theirs inside a backend a consumer could not open.

Every model records one of three outcomes in its `mlx-models-<class>.md` entry:

- On-device trainable → the minimum shipped set below ships with the model.
- Offline-only → the reference recipe needs what a device cannot hold: a discriminator stack (vocoders,
  codecs), a large batch of negatives (contrastive CLIP), or weights past the working set (SDXL, FLUX,
  a language model above 4B at float precision). The entry names the constraint and the offline route
  (train in Python, merge, then convert or load through the ordinary factory).
- Untrainable here → no differentiable objective exists or the reference publishes no training code.
  The entry names it.

Shipping inference and saying nothing about training is the failure this rule stops.

**Choosing the level.** Take the reference's own recipe first, then the cheapest level a device holds
that still answers the consumer's question:

- probe → a small head over frozen features (CLIP, any embedder);
- head retarget → the backbone frozen, the head trained to the consumer's own classes (segmenters,
  detectors);
- zero-reference → a loss over the output's own properties, no labels (Zero-DCE);
- LoRA → detours on the attention projections, everything else frozen (Whisper, language and
  vision-language models at 4B and under, SD 1.5 attention);
- full → every weight, for the small networks (restoration and enhancement CNNs, the speech
  enhancers under a few million parameters).

The entry records the level and the reason.

**The minimum shipped set** when a model is trainable:

1. A public `network(weightsURL:configuration:)` builder returning the `Module`. Nil weights is the
   random initialization, which is training from scratch; a released or fine-tuned file loads through
   `NFKMLXWeights.loadCheckpoint` with the transpose gate. A retargetable head takes its new size here
   and drops the checkpoint's head (the SegFormer pattern), because MLX adopts shapes rather than
   validating them.
2. A freezing policy: a `Trainable` enum or named parameter groups (backbone, head, attention). A
   frozen group's normalization statistics do not move either; a BatchNorm backbone under a head-only
   run stays in evaluation mode while its dropout still drops, and tests assert both.
3. An objective ported from the reference's training code, not its paper, with a separable
   `loss(outputs:targets:)` so `run_reference.py <model>_loss` scores identical tensors. A wrong loss
   is invisible in a fine-tune's output; the oracle is the only check that catches it, and the first
   Zero-DCE port was wrong in all four losses.
4. A data adapter for the modality: images through `NFKMLXTrainingData`, audio through the model's own
   front end, text through the release tokenizer and chat template with a loss mask over the prompt.
5. A `fineTune` recipe over `NFKMLXTrainer`, and `NFKMLXLoRA` where LoRA is the level, whose defaults
   (optimizer, learning rate, clipping) are the reference's.
6. The round trip: `NFKMLXWeights.save`, then a reload through the model's own factory that reproduces
   the forward (`NFKMLXCheckpointRoundTripTests`). The fine-tuned file must also load through the
   `@objc` factory, which is the Objective-C reach a closure-taking recipe can have. A saver that copies
   files from the release it started from goes through `NFKMLXSaveDirectory`:
   `write(_:toDirectoryURL:release:copying:)` saves in place when the directory is the release itself,
   removing the numbered parts and the index that the saved `model.safetensors` replaces, and copies the
   listed files otherwise, `replacing(_:write:)` writes any other file whole beside its
   destination and renames it into place, `copyFile(at:to:)` writes a linked file as the file the link
   names, `requireNotInside` refuses a directory inside the release for a saver that copies the release's
   subfolders, and `requireFoldersApart` refuses a written subfolder that is a link into the release or is the release,
   and a written file or folder the release reaches through a link of its own
   (`NFKMLXSaveDirectoryTests`). A saver never removes a destination before its
   replacement is complete.
7. Tests on the tiny configuration: the loss falls over a few steps; the targeted parameters move and
   the frozen ones do not (`testAFineTuneMovesTheSqueezeExciteAndHardswishBlocks` is the pattern); the
   objective parity test; the round-trip test.
8. Every listing in `mlx-parity-checklist.md` ("Customization is part of parity").

Everything a consumer calls in that set is public. A recipe that compiles only under `@testable import`
is not shipped.

**The public surface.** `NFKMLXWeights`, `NFKMLXQuantization`, and `NFKMLXError` are public, so the
whole path — build, train, `save`, reload through the model's own factory, catch what it throws — is
callable by an app that links the package as an ordinary dependency. `Examples/MLXCustomizationExamples.swift`
holds the customization snippets and imports `InferKitMLX` WITHOUT `@testable`, which is what keeps
that true: a recipe that slips back behind `internal` breaks the examples build rather than being
found by a consumer. Every other file in that target still imports `@testable`, because a gallery
example reaches for internals a consumer does not need.

**The default optimizer is PyTorch's.** mlx-swift's `Adam` and `AdamW` leave out the bias correction
of the moment estimates unless `biasCorrection: true` is passed, and every PyTorch Adam applies it.
Without it each update is `(1 − β1ᵗ) / √(1 − β2ᵗ)` times the reference's: 3.2 at step one with betas
0.9 and 0.999, about 6.5 near step ten, 1.3 at step one thousand, and 16 at step one with β1 0.5. Ten
recipes shipped with the uncorrected default until 2026-09-23. `NFKMLXReferenceOptimizers` builds them
now: `adamW(learningRate:betas:eps:weightDecay:)` is `torch.optim.AdamW`,
`adamW(learningRate:weightDecay:exempting:)` splits the parameters into a decayed and an undecayed
group through `MultiOptimizer`, `adamW(learningRate:betas:over:group:)` gives each parameter its own
rate multiple and weight decay (one optimizer per distinct pair), and `l2Adam(learningRate:weightDecay:)` is
`torch.optim.Adam` with its `weight_decay` added to the gradient. `NFKMLXReferenceOptimizersTests`
holds each to PyTorch's first step.

**A TensorFlow reference trains under Keras's `Adam`.** Keras folds both bias corrections into the
step size and adds epsilon to the square root of the UNCORRECTED second moment:
`α = lr·√(1 − β₂ᵗ)/(1 − β₁ᵗ)`, then `θ −= α·m/(√v + ε)`, with ε 1e-7. PyTorch adds its ε (1e-8) to the
corrected one, and the two differ wherever a gradient is near ε. `NFKMLXKerasAdam` is Keras's form, with
the moments updated as Keras writes them (`m += (g − m)(1 − β₁)`) and single-precision step scalars.
Basic Pitch's recipe runs it, held within 9.4e-7 of the reference's first step from its own gradients.

**SGD groups, AMSGrad, and a folded LSTM bias.** `NFKMLXReferenceOptimizers.sgd(learningRate:momentum:over:group:)`
is `torch.optim.SGD` over a configuration's parameter groups, each with its rate multiple and its weight
decay, which joins the gradient. It builds `NFKMLXSGD`, which computes what mlx-swift's `SGD` computes,
momentum buffer included, and keeps state a checkpoint can carry.
DeepLab's and BiSeNet's recipes run it. `NFKMLXAMSGrad` is `torch.optim.Adam(amsgrad=True)`, which PANNs
trains with: the denominator holds the running maximum of the second moment. A PyTorch LSTM keeps
`bias_ih` and `bias_hh`, where MLX's `LSTM` keeps their sum. Both receive the gradient the sum
receives, and Adam moves each by the same step, so the sum moves twice as far. Silero VAD's recipe gives
the folded bias twice the rate, which moves it exactly as the pair moves (norm ratio 1.000005 against
`tune.py` after two steps).

**A batch normalization after a global pool needs a batch.** DeepLab's ASPP pooling branch and
BiSeNet's attention refinement, global-context, and fusion modules normalize one pooled value per image.
In training mode, a batch of one gives such a normalization one value per channel: torch raises, and
MLX normalizes it to zero and leaves only the bias. Both recipes take batches of two or more and throw
`NFKMLXError.trainingDataMismatch` on one, as their references train on 8 to 32.

**MLX folds the biased batch variance into the running variance.** MLXNN's `BatchNorm` updates
`running_var` with the batch's population variance, where torch uses the unbiased one, so a
normalization that trains writes statistics `(n − 1) / n` of the reference's (`mlx-runtime-gotchas.md`).
The step itself matches, since both normalize with the population variance. Over the feature maps the
recipes normalize the gap is negligible; over a pooled map, where `n` is the batch size, a batch of two
halves the statistics. Every normalization a recipe trains against a PyTorch reference builds
`NFKTorchBatchNorm`, a `BatchNorm` that folds the unbiased variance as torch does, sums its statistics
one axis at a time, and evaluates exactly as `BatchNorm` does
(`testAPooledNormalizationFoldsTheUnbiasedVarianceAsPyTorchDoes`): FRCRN, RetinaFace, BiSeNet V1,
DeepLab's head and ResNet backbone, GTCRN, PANNs, SegFormer's decode head, YOLO v8 and v10–26,
RT-DETR, and MarbleNet. `NFKBasicPitchBatchNorm` does the same for Keras.

**A gradient through nearly dead BatchNorm channels needs accurate batch statistics.** A channel whose
inputs vary less than the epsilon normalizes rounding, magnified up to `1/√ε` (316 at 1e-5), so its
gradient carries whatever error the batch mean and variance carry. MLX's reductions over leading axes
lose those digits on both devices; on the CPU they add in order in float32 (`mlx-runtime-gotchas.md`,
"MLX's CPU reductions accumulate in order"). FRCRN's release is the measured case: with MLXNN's
`BatchNorm` the first UNet's GPU gradients landed 4.3% from float64, against 1.2% to 1.9% for the
reference's own float32. `NFKTorchBatchNorm` sums the statistics one axis at a time in the corrected
two-pass form and lands them within 2.7e-3 on the GPU and 3.2e-3 on the CPU. Every PyTorch-referenced
normalization a recipe trains builds it; RetinaFace's CPU gradients on random weights moved from 4% to 5%
to within 1.6e-5 of float64. The parity test records the reference at float64 too and holds the release's
gradients to it. It keeps a control with every epsilon at 1e-2, and a control can hold a kink tie of its
own: FRCRN's has one LeakyReLU input within 1.5e-4 of zero carrying a cotangent 14 times the layer's RMS,
where the port's GPU and the reference's float32 both land 5% to 10% from float64. The control's
gradients are held no farther from float64 than 1.5 times the reference's float32. MLX's CPU cannot run a
convolution in float64, so the port's own float64 gradient is not available.

**A rounding tie at an activation is pinned, not bounded.** A ReLU or LeakyReLU input within a few
float32 steps of zero takes either side in two implementations, and behind a BatchNorm that one element
moves every gradient upstream of it, by up to 1e-3 on RetinaFace and 10% on FRCRN's control. No float32
port can land such an element on float64's side every time. The oracle records the float64 forward's
activation signs (`KinkRecorder` in `run_reference.py`: whole masks, or the index and sign of each input
within a tolerance of zero for a large network), and the parity test reruns its forward with them pinned.
What is left is the backward: RetinaFace's twelve gradients and FRCRN's release and control then land at
the float32 floor. The unpinned comparison keeps a bound that admits the measured ties.

**A clipped step evaluates its gradients before their norm (2026-11-21).** `NFKMLXTrainer`'s
`clipGradientNorm` reads the gradients one parameter at a time. Built lazily from the norm, the
backward ran to the first parameter's gradient and held each later block's recomputed activations until
the norm reached its gradients: 0.53 GB a block in Wan 2.1 1.3B's 4,680-token LoRA step, so 2 blocks took
5.15 GB above the weights and 8 blocks 8.33 GB. The trainer now evaluates every gradient in one pass,
then clips: 4.81 and 5.14 GB, the values bit-identical. An unclipped step was already flat (4.58 and 4.84 GB).

**A long attention trains in query blocks (2026-11-21).** Under a gradient, `NFKMLXAttention`
runs the separate operations in both directions (`mlx-runtime-gotchas.md`, "A gradient never takes MLX's fused
attention"), so a step holds whole `[B, H, N, N]`
score matrices. `NFKMLXBlockedAttention` is a custom function with MLX's values: its forward attends one
512-query block at a time, and its backward recomputes each block's softmax over the full key row and forms
that block's query, key, and value gradients from it. An additive mask enters as a constant. Each block
waits (`depends`) on the block before it: in the forward on its output, in the backward on its key and
value sums and its query gradient. Left lazy, MLX forms every block's scores before the first sum, or holds
every block's score gradient until the queries' gradients join; with the query gradient unchained, Wan
Animate 14B's geometry (40 heads, 9,360 tokens, one score matrix 14.0 GB) peaked at 17.28 GB above its
inputs, and chained at 4.97 GB. Its gradients match MLX's within 1e-5 relative, masked or not
(`NFKMLXBlockedAttentionTests`).

`NFKMLXBlockedAttention.isTraining`, a task-local, routes `NFKReferenceRounding.flashAttention`, and
TRELLIS's and TripoSG's dense attention, through it for an attention longer than two blocks; an inference on
another task keeps MLX's attention. A half-precision `flashAttention` keeps its reference-rounding forward
for each query block and takes the blocked float32 backward (2026-12-18). A 4-bit base's adapters leave the
queries, keys, and values in bfloat16, and that forward differentiated directly holds every key block's
float32 scores: a 4-bit FLUX 3 Image Klein step at 1024 pixels passed 32 GB before and peaks at 8.33 GB
blocked. The forward stays within a bfloat16 step of the unblocked one and the gradients within 1e-2
relative of float32 attention's (`NFKMLXBlockedAttentionTests`). The recipes that set it for their run: Wan, Wan Animate, Wan
Dancer, Wan S2V, Self-Forcing, SkyReels V3 Avatar, LTX-2, LTX-Video, FLUX 3 Image Klein, TRELLIS (both flows,
and Hi3DGen's through them), Stable Audio, and TripoSG. A backward's peak above its inputs, measured at each release's geometry:

| Geometry | One score matrix | MLX | Blocked |
|---|---|---|---|
| Stable Audio, 24 heads × 64, 1,024 tokens | 0.10 GB | 0.32 GB | 0.45 GB (so two blocks stay on MLX's path) |
| TRELLIS structure flow, 16 × 64, 4,096 | 1.07 GB | 3.27 GB | 1.47 GB |
| LTX-2 video, 32 × 128, 6,144 | 4.83 GB | not run | 3.01 GB |
| Wan Animate 14B, 40 × 128, 9,360 | 14.02 GB | not run | 4.97 GB |

**The key gradient sums over 64-query chunks (2026-12-03).** A block's share of the key gradient,
`scoreGradientᵀ · queries`, adds the block's 512 queries in one float32 matrix product, and the key gradient is a
sum of terms that largely cancel. Formed that way, TripoSG's cross-attention key gradient (block 20, the "cond"
LoRA step) landed 2.2 times as far from the float64 result as torch's, and its self-attention key gradient 1.28
times; the query and value gradients and the output sat within the floor. A float64 probability matrix left the
miss unchanged (1.39, 2.11), and a float64 key product closed it (0.33, 0.19), which placed it in that product's
sum. `keyProduct` sums 64 queries per matrix product and adds the chunks in order: 0.40 and 0.28 times torch's
gap (`NFKMLXTripoSGTrainingTests.testTheAttentionBackwardMatchesItsFloor`, record
`IK_PARITY_TRIPOSG_FLOOR_ATTENTION`). The row term Σ dP · P is formed from the recomputed probabilities, which
keeps it consistent with them, and stays as it is.

**The linear layers' products can sum in chunks while a model trains (2026-12-07; off by default,
2026-12-08).** MLX's float32 matrix product adds a contraction into one running sum per output. TripoSG's
LoRA objective (190 seams, held by the signed-rank test against 27 summation-order reruns of the reference)
sits at z 1.94 under it, just inside the bar; computing every linear in float64 earlier halved block 20's
excess, which placed the remainder in the linear products. `NFKMLXChunkedProducts` sums each float32 product
64 terms at a time and adds the chunks in a pairwise tree, in the forward and in both products of the
backward (a custom VJP). Under it the objective's z is −7.19, no seam lies beyond the widest rerun, and the
gradients' distance from float64 falls to 0.55 times (conditioned case) and 0.06 times (drop case).

- `NFKMLXChunkedProducts.isEnabled` is false by default. The memory below decided it: TripoSG passes its
  bar without the chunking, and a large float32 backward would pay several GB.
- `NFKMLXTrainer.train` runs its steps in the scope (`NFKMLXChunkedProducts.isTraining`), so with the switch
  on every recipe takes it. A test that forms the gradients itself opens the scope with
  `NFKMLXChunkedProducts.training { }` to compute what the recipe computes.
- The models build their linear layers as `NFKTrainingLinear`, which takes the chunked product in the
  scope and MLXNN's otherwise. `NFKLinear`, which loading puts in place of each biased one, keeps its
  half-precision single-row rounding and chunks the same way. `NFKMLXLoRALinear` and Phi-4-multimodal's
  mixture LoRA chunk their base product and both adapter products; `NFKMLXAdaptedLinear` chunks its base
  product, and a held adapter's detour keeps MLX's. A new model builds `NFKTrainingLinear`, never MLXNN's
  `Linear`.
- A half-precision product, a product whose three contractions (K in the forward, N in the input gradient,
  the rows in the weight gradient) are each at most 64 terms, and a quantized base keep MLX's product.
  Inference never chunks. A LoRA up-projection contracts over its rank in the forward and over the output
  channels in its input gradient, so it chunks.
- Memory: each chunk allocates a partial the size of the product's output. MLX releases a buffer only when
  its command buffer completes, and its evaluation queues a product's chunks well ahead of the GPU, so a
  product holds most of its partials at once (`depends` on the running sums orders the chunks and does not
  bound them). Measured on one product: 124 of 128 partials of 4 MB (496 MB), 207 of 256, all 64 of 16 MB
  (1 GB); with MLX's memory limit 64 MB above the operands, evaluation waits and peaks at 120 MB. TripoSG's
  float32 objective pass peaks at 15.4 GB with the chunking, against 13.3 GB with MLX's product and 17.4 GB
  for a test-only version without the `depends` ordering. The recipe's 16 GB-tier runs (half precision, an
  8-bit base) keep MLX's product (3.96 GB peak).

**The schedule is the reference's too.** `NFKMLXTrainer.train(…learningRateSchedule:)` multiplies every
group's base rate by an `NFKMLXLearningRateSchedule` before each step and restores the rates when the
run ends. A `MultiOptimizer`'s groups keep their ratios. The schedules are the references' own formulas,
checked against their code at sample steps:

- `cosine(steps:endScale:)` → fvcore's `CosineParamScheduler`, with step `k` at `k / steps`, as SAM 2's
  trainer passes `where`.
- `poly(steps:power:warmupSteps:warmupRatio:)` → mmcv's `poly` policy and its linear warm-up.
- `inverseSquareRoot(steps:timescale:warmupSteps:cooldownSteps:)` → SAM 3's
  `InverseSquareRootParamScheduler`. It returns 0 at step zero, as the reference does.
- `linearWarmup(steps:)` → cosmos-predict1's `WarmupLambdaLR`, `(k + 1) / warmup`.
- `linearWithWarmup(steps:warmupSteps:)` → transformers' `get_linear_schedule_with_warmup`, the
  `Trainer`'s default, which W2V-BERT's recipe runs.
- `nemoPolynomialHoldDecay(steps:warmupRatio:holdRatio:power:minimumScale:)` → NeMo's
  `PolynomialHoldDecayAnnealing`, which the MarbleNet VAD recipe runs (`run_reference.py vad_training`).
- `ultralytics(steps:stepsPerEpoch:warmupEpochs:finalScale:)` → ultralytics' per-epoch linear schedule
  and its warm-up, which the YOLO recipes run (`run_reference.py yolo_training_setup`).
- `openJevDeBERTa(steps:)` → the release's `train_encoder.py` `LambdaLR`: a linear warm-up over the
  first 6% of the run, then a linear decay to zero.
- `fairseqInverseSquareRoot(warmupSteps:initialScale:)` → fairseq's `inverse_sqrt`, a linear warm-up then
  `√(warmup / k)`, update `k` at count `k`; equal to the reference at every count (`run_reference.py trocr_loss`).
- `mmengineWarmupCosine(steps:warmupRatio:startFactor:)` → mmengine's `LinearLR` then `CosineAnnealingLR`,
  the warm-up `end − begin − 1` steps long as `LinearParamScheduler` counts it; equal to mmengine's own
  schedulers at every step (`run_reference.py sa2va_loss`).
- `exponentialWarmupPoly(steps:power:warmupSteps:warmupRatio:)` → BiSeNet's `WarmupPolyLrScheduler`:
  `warmupRatio^(1 − k / warmupSteps)` during the warm-up, then `poly`; within 6e-8 of the reference at
  every step of a 1,500-step run (`run_reference.py bisenet_loss`). `poly(steps:power:)` without a
  warm-up is torchvision's `PolynomialLR` as DeepLab's `train.py` builds it, within 6e-8 over 45 steps
  (`deeplab_loss`).
- `warmupCosine(steps:warmupSteps:startScale:endScale:)` → V-JEPA 2's `WarmupCosineLRSchedule`, which
  steps before each update, so update `k` runs at step `k + 1`; equal to the reference at every step
  (`run_reference.py vjepa2_probe`).
- `multiStep(milestones:gamma:)` → torch's `MultiStepLR`, the rate times `gamma` for every milestone at
  or before the step; RetinaFace's `adjust_learning_rate` falls at the iteration that reaches each
  milestone, which this matches.

A recipe's nil `learningRateSchedule` is its reference's schedule when the recipe builds the reference
optimizer, and a constant rate when the caller passes an optimizer, since the caller then chose the rate.
An explicit schedule applies to either. `.constant` holds the rate. A warm-up counted in steps runs at its full
length: SegFormer's 1,500 steps and the Cosmos Tokenizer's 5,000 keep a shorter run below the base rate
throughout.

Each recipe's reference, and what it still sets that the recipe's defaults do not. The decay
exemptions, schedules, and gradient clips were each read from the reference's own optimizer code or
configuration on 2026-09-30 (sources under `inferkit-validation/sources/decay-audit/` and
`reference-sources/`); a row records a difference only where one remains. Dropout is in that
column. All-In-One, VAD, DeepLabV3, Silero VAD, the PANNs tagger, and HT Demucs build it at their references'
rates; every other recipe that has one exposes it off by default, and the row names the property that
turns it on. A reference whose training runs none (Wav2Vec2 / HuBERT, V-JEPA 2, RT-DETR, YOLO,
Cosmos, Zero-DCE, Zero-DCE++, Basic Pitch, Conv-TasNet, GTCRN, NU-Wave 2, Open-Jev, the denoiser, Demucs v2, NAFNet, fast style
transfer, AdaIN) lists nothing for it.

| Recipe | Reference optimizer | Not reproduced |
| --- | --- | --- |
| Zero-DCE | `lowlight_train.py`: `torch.optim.Adam`, 1e-4, weight decay 1e-4 (added to the gradient), clip 0.1 | — |
| NAFNet | megvii-research/NAFNet 2b4af71 basicsr `ImageRestorationModel` and each release's `options/train` file: `torch.optim.AdamW` 1e-3, betas 0.9 / 0.9, decay 0 (SIDD) or 1e-3 (GoPro, REDS) on every parameter, `clip_grad_norm_` at 0.01 (`use_grad_clip`, on by default), `CosineAnnealingLR` to 1e-7 over 200,000 or 400,000 updates (`NFKMLXNAFNetTrainingRecipe`); `PSNRLoss`; a 256-pixel paired crop, with flips and a transpose for GoPro and REDS | the batch of 32 or 64 (8 GPUs, `batchSize`); the recipe steps on the batch `examples` returns. The GoPro and REDS releases run `NAFNetLocal`, whose channel attention pools over a window 1.5 times the training crop; at the 256-pixel crop that window covers the input, so training pools globally as `NAFNet` does |
| SwinIR | cszn/KAIR fc1732f `models/model_plain.py` with `options/swinir`: `torch.optim.Adam`, betas 0.9 / 0.999, decay 0, no clip, at 1e-4, half the options' 2e-4; `nn.L1Loss`; the rate halved at 50, 80, 90, and 95 percent of the run; stochastic depth rising to 0.1; `averageDecay` for the published weight average | the batch of 32 pictures, where the recipe steps on the batch `examples` returns; the real-world releases' adversarial stage |
| HAT | XPixelGroup/HAT 1638a9a `options/train`, the ImageNet fine-tune: `torch.optim.Adam` 1e-5, betas 0.9 / 0.99, decay 0, no clip; `L1Loss`; the rate halved at 50, 80, 90, and 96 percent of the run; stochastic depth rising to 0.1 | the batch of 4 on each GPU; Real-HAT-GAN's adversarial stage |
| BasicVSR | open-mmlab/mmagic 0a560bb `configs/basicvsr/basicvsr_2xb4_reds4.py`: Adam 2e-4, betas 0.9 / 0.99, no decay, no clip, the flow network at an eighth of the rate; a cosine over the run to 1e-7 | the flow network's own floor, which ends at an eighth of the reference's; the 5,000 updates that hold the flow network, which `trainable: .propagation` runs as a stage of its own; the batch of 8 clips, where the recipe steps on the batch `examples` returns |
| Fast style transfer | pytorch/examples acc295dc `fast_neural_style/neural_style/neural_style.py train`: `torch.optim.Adam` 1e-3, no decay, no clip, a constant rate, every parameter from `TransformerNet()`; content weight 1e5 over relu2_2 and style weight 1e10 over the Gram matrices of relu1_2, relu2_2, relu3_3, and relu4_3 (`NFKMLXStyleTransferObjective`) | `Resize(256)` and `CenterCrop(256)` over COCO 2014, the caller's data choice; the batch of 4 and two epochs |
| AdaIN | naoto0804/pytorch-AdaIN 47950d0 `train.py`: `torch.optim.Adam` 1e-4 over the decoder, divided by `1 + 5e-5 · i` before update `i` (`adjust_learning_rate`, `NFKMLXAdaIN.referenceSchedule`), no clip; content weight 1, style weight 10 (`NFKMLXAdaINObjective`); `RandomCrop(256)` (`NFKMLXAdaINAugmentation`) | `Resize((512, 512))` before the crop, the caller's data choice; the batch of 8 over 160,000 updates; `InfiniteSamplerWrapper` reseeding NumPy from the clock after each pass |
| Zero-DCE++ | Li-Chongyi/Zero-DCE_extension 09f202b `Zero-DCE++/lowlight_train.py`: `torch.optim.Adam`, 1e-4, weight decay 1e-4 (added to the gradient), clip 0.1, a constant rate; the estimator at scale factor 1 (`NFKMLXZeroDCEPlusObjective.scaleFactor`) | `dataloader.py`'s 512-pixel resize, the caller's data choice; the batch of 8 |
| SegFormer | NVlabs `segformer.*.py` (mmseg): AdamW 6e-5 and 6e-4 for the decode head (`head` ×10), betas 0.9 / 0.999, decay 0.01, none on `norm` parameters (the encoder's layer norms), no clip; `poly` (power 1) after a 1,500-step linear warm-up from 1e-6 | none for dropout: NVlabs' classifier `Dropout2d` 0.1 and the drop path rising to 0.1 (`local_configs/segformer/*`, `mix_transformer.py`, in the store at `sources/segformer`, commit 65fa8cf) are off by default; `NFKMLXSegFormerNet.dropout = .reference` applies them |
| SAM 2 | `sam2.1_hiera_b+_MOSE_finetune.yaml`: AdamW 5e-6, and 3e-6 for the image encoder with the trunk decayed 0.9 per layer (`pos_embed` exempt), decay 0.1, none on `*bias*` or `nn.LayerNorm` (`LayerNorm2d` decays), clip 0.1; cosine to a tenth | — |
| SAM 3 | `odinw_text_only_train.yaml`: AdamW 8e-5 for the transformer, decay 0.1, the same exemptions, clip 0.1; inverse square root (timescale 20) with a 20-step warm-up and a 20-step cool-down | the backbones' rates (2.5e-5 vision, 5e-6 language, layer decay 0.9): the recipe trains from precomputed features, so neither backbone is in it. The DETR encoder's and decoder's dropout, 0.1, is off by default: `NFKMLXSAM3DetectorNet.dropout` applies it |
| Cosmos Tokenizer | cosmos-predict1 post-training (`tokenizer/training/configs`): AdamW 1e-4, betas 0.5 / 0.999, decay 0.01 on every parameter; the global gradient norm clipped at 1 (the `basic` callbacks' `GradClipCallback`); a 5,000-step linear warm-up | none for precision: the reference's bfloat16 is `precision: .bfloat16`, off by default; the reference's EMA of the trainable weights (`ema.enabled`, beta 0.9999) is the recipe's `weightAverageDecay`, off by default because at 0.9999 the average needs on the order of 10,000 steps to follow the training |
| Sa2VA | `sa2va_finetune.py` (xtuner/mmengine): AdamW 4e-5, betas 0.9 / 0.999, decay 0.05 on every trained parameter, clip 1; `LinearLR` from 1e-5 over 5% of the run, then `CosineAnnealingLR` to zero; LoRA rank 128, alpha 256, with the embeddings and head whole | LoRA dropout 0.05 (`loraDropout:`), the bfloat16 autocast (`precision: .bfloat16`), and the batch of two with 16-step accumulation (`accumulationSteps: NFKMLXSa2VA.referenceAccumulationSteps`, 32), each off by default. On the InternVL3 releases (`drop_path_rate` 0.1) the reference drops paths in the frozen vision encoder, because xtuner 0.1.23 freezes it by `requires_grad_(False)` alone (`model/internvl.py:88`), mmengine's loop calls `model.train()` (`runner/loops.py:113`, `:286`), and timm's `DropPath` drops in training mode. It is off by default: `NFKMLXSa2VANet.visionDropPath`, set from the configuration's `visionDropPathRate`, applies it, frozen tower included. Sa2VA-1B, 8B, and 26B set the rate to 0 |
| Florence-2 | none published; the release's `labels=` loss with the translators' defaults: AdamW 1e-4, no decay, clip 1, LoRA rank 8 on the decoder's query and value projections | the rate and the level are this package's, and so is the constant schedule (the `Trainer` default decays linearly to zero). The vision tower's drop path (0.1 in every release) is off by default: `NFKMLXFlorence2Net.visionDropPath` applies it, frozen tower included. The release's dropout, attention dropout, and activation dropout (0.1 each) are off by default: `NFKMLXFlorence2Net.dropout`, set from `NFKMLXSeq2SeqDropout(releaseDirectoryURL:)`, applies them, frozen layers included. The `Trainer`'s batch of 8; the recipe steps on one example |
| Table Transformer | microsoft/table-transformer `structure_config.json` / `detection_config.json`: AdamW 5e-5, 1e-5 for the backbone (its last three stages; DETR freezes the stem and the first stage), decay 1e-4 on every parameter, clip 0.1; `StepLR` 0.9 per epoch | the batch of two, which `accumulationSteps: NFKMLXTableTransformer.referenceAccumulationSteps` reaches (the recipe steps on one image by default). DETR's dropout 0.1 (`structure_config.json`, `detection_config.json`) is off by default: `NFKMLXTableTransformerNet.dropout`, set from the configuration's `dropout`, applies it where `detr/models/transformer.py` does (residual branches, attention probabilities, inside the feed-forward) |
| TrOCR | microsoft/unilm `trocr` (fairseq): `adam` with decoupled decay 1e-4 at 2e-5 (IAM, receipts) or 5e-5 (SROIE), betas 0.9 / 0.999, no clip; `inverse_sqrt` with a 500- (800-) update warm-up from 1e-8; every weight trained | none for the optimizer: the default is fairseq's own `adam` (`NFKMLXFairseqAdam`), epsilon before the second-moment bias correction. The fp16 flag with dynamic loss scaling is `precision: .float16`, off by default. The decoder's dropout 0.1 (each release's `config.json`) is off by default: `NFKMLXTrOCRNet.dropout` applies it. The batch: 8 lines a step for IAM, and 16 lines over 16 accumulated steps (256 an update) for SROIE (`--batch-size`, `--update-freq`); the recipe steps on one line, and `accumulationSteps: NFKMLXTrOCR.iamAccumulationSteps` (8) or `.sroieAccumulationSteps` (256) reaches the reference's update |
| V-JEPA 2 probe | `evals/video_classification_frozen`: AdamW over the whole `AttentiveClassifier`, decay on every parameter, no clip; `WarmupCosineLRSchedule` stepped before each update, no warm-up, a cosine to zero (`NFKMLXLearningRateSchedule.warmupCosine`). The configurations sweep twenty heads (rates 5e-3, 3e-3, 1e-3, 3e-4, 1e-4 by decays 0.01, 0.1, 0.4, 0.8); the default is the first | the sweep itself (the recipe trains one head; `learningRate:` and `weightDecay:` pick another). The bfloat16 autocast is `precision: .bfloat16`, off by default |
| Wav2Vec2 / HuBERT CTC | transformers `run_speech_recognition_ctc.py` (the copy beside `facebook/wav2vec2-xls-r-2b`): the Trainer's AdamW at 5e-5, no decay, clip 1.0, a linear decay with no warm-up; every dropout and layer drop 0, `mask_time_prob` 0.05, the feature encoder frozen, `ctc_loss` reduced by mean | bitsandbytes' 8-bit optimizer states (`Adam8bit`), a CUDA memory saving over the same Adam update; the per-device batch of padded utterances |
| W2V-BERT CTC | Hugging Face's W2V-BERT recipe: `Wav2Vec2BertForCTC` with `add_adapter`, every parameter trained by the Trainer's AdamW at 5e-5, no decay, clip 1.0, a 500-step linear warm-up then a linear decay (`linearWithWarmup`); every dropout named in the recipe, layer drop, and `mask_time_prob` 0 | `conformer_conv_dropout` and `final_dropout` (the release's 0.1) are off by default: `NFKMLXWav2Vec2BertNet.dropout`, set from `NFKMLXWav2Vec2BertDropout(configurationURL:)`, applies them; fp16 is `precision: .float16`, and the 32-utterance update `accumulationSteps: NFKMLXWav2Vec2Bert.referenceAccumulationSteps`, both off by default |
| Chronos-Bolt | AutoGluon 077daa6 `timeseries/models/chronos`, over transformers' `Trainer`: AdamW 1e-5 with no decay, a linear decay to zero, clip 1; 1,000 steps of 32 windows | dropout 0.1 is off by default on a network you build (`NFKMLXChronosNet.dropout`) and on in the run from a weights file (`NFKMLXChronosFineTuneOptions.dropout`); the run length and the batch are the caller's |
| TimesFM 2.5 LoRA | google-research/timesfm `finetune_lora.py`: PEFT LoRA rank 4, alpha 8 on every linear layer; AdamW 1e-4, decay 0.01; `CosineAnnealingLR` over the run; clip 1.0; batches of 32 windows | none: the bfloat16 load (`precision: .bfloat16`), and LoRA dropout 0.05 (`loraDropout:`) are each off by default. The 32-window batch is what `windows` returns each step (`NFKMLXTimesFM.referenceWindowsPerStep`) |
| open-jev-deberta | `train_encoder.py`: AdamW 3e-5 for the encoder and 1e-3 for the head, decay 0.01, clip 1; a linear warm-up over the first 6% of the run, then a linear decay to zero (`NFKMLXLearningRateSchedule.openJevDeBERTa(steps:)`) | the encoder's dropout (0.1) is off by default: `net.backbone.dropout`, set from `NFKMLXDeBERTaV2Dropout(configURL:)`, applies it; the batch of 16 (`--batch`, `NFKMLXOpenJevDeBERTa.referenceBatchSize`), where `batchSize` defaults to 1 |
| Open-Jev | `jev/train.py`: AdamW for the adapter and the head (5e-5 and 1e-4 for 2B and 9B, 2e-5 and 5e-5 for 27B, from each release's `provenance.json`), decay 0.01, clip 1, a constant rate, gradient accumulation 4 (`batchSize`) | — |
| Whisper, the translators, TranslateGemma, Granite 4.0-H, Nemotron-H, the dense Qwen, Qwen3.5 hybrid, and Gemma 3 decoders | no script beyond the model's `labels=` loss: transformers' `Trainer` default, AdamW with no decay, clip 1.0 | the rate (1e-4 here, 5e-5 there) is this package's, and so is the constant schedule (the `Trainer` default decays linearly to zero). The release dropouts a `labels=` fine-tune runs (OPUS-MT 0.1, M2M-100 0.1 with attention dropout 0.1 and layer drop 0.05, MADLAD-400 0.1) are off by default: the network's `dropout`, set from `NFKMLXSeq2SeqDropout(releaseDirectoryURL:)`, applies them, the frozen encoder under LoRA included. TranslateGemma, Granite, Nemotron-H, and the dense Qwen, Qwen3.5, and Gemma 3 releases set none; Whisper's release configs are not in the store. The `Trainer`'s batch of 8 (`per_device_train_batch_size`, `NFKMLXFineTune.transformersTrainerBatchSize`); each of these recipes steps on one example unless `accumulationSteps` says otherwise |
| Qwen3-VL retrieval and the text-embedder adapter | sentence-transformers' trainer default: AdamW with no decay, a bias-corrected Adam, clip 1 | the rate (1e-3 here, 5e-5 there), and the schedule: the trainer's default (`lr_scheduler_type` `linear`) decays to zero, where the recipe holds the rate |
| SmolVLM2 | huggingface/smollm `vision/finetuning/Smol_VLM_FT.ipynb`: transformers' `Trainer` with AdamW 1e-4, decay 0.01, clip 1, a 50-update warm-up and a linear fall to zero; LoRA at rank 8 | the 16 examples an update averages, which `accumulationSteps` sets |
| Qwen3-VL | QwenLM/Qwen3-VL 96588727 `qwen-vl-finetune` (`train_qwen.py`, `scripts/sft_qwen3_4b.sh`): AdamW 1e-5, no decay, clip 1, a warm-up over 3% of the run and a cosine to zero; LoRA at rank 8, alpha 16, dropout 0.05 | the 16 examples an update averages, which `accumulationSteps` sets |
| Gemma 2 | google-gemini/gemma-cookbook 51a01b8 `[Gemma_2]Finetune_with_LORA.ipynb`: AdamW 2e-4, decay 0.001, clip 0.3, a cosine over the run; LoRA at rank 8, alpha 16, dropout 0.2 | the 4-bit NF4 base, held in float32 or bfloat16 here |
| CLIP and SigLIP 2 probes (`NFKMLXEmbeddingProbe`) | CLIP's own probe is an L-BFGS logistic regression; AdamW 1e-3 with decay 0.01 is this package's | — |
| ModernBERT reranker | sentence-transformers b202eac `training_gooaq_bce.py`: AdamW 2e-5 with no decay, clip 1; a warm-up over a tenth of the run, then a linear decay to zero; `pos_weight` the irrelevant pairs per relevant one | the script's batch of 64 (8 here) |
| NeuralG2P | no reference; torch's Adam 1e-3, clip 1, a warm-up over a tenth of the run, then a linear decay to zero, all this package's choice | none |
| SGMSE+ | sp-uhh/sgmse 1961cf4 `ScoreModel.configure_optimizers`: Adam 1e-4, no decay, no clip, a constant rate; `torch_ema` at 0.999, held to `(1 + n) / (10 + n)` early on | the batch of 8, where the recipe steps on the batch `examples` returns |
| StoRM | sp-uhh/storm 257e963 `StochasticRegenerationModel`: SGMSE+'s Adam and average over both networks (`trainsPredictor: false` holds the first) | the batch of 8, as above; `centered` stays on, where the repository's command line leaves it off |
| IS-Net and U²-Net | xuebinqin/DIS b6764e2 and U-2-Net ac7e1c8: `torch.optim.Adam` 1e-3, betas 0.9 / 0.999, no decay, no clip, a constant rate | the batches of 8 and 12, where the recipe steps on the batch `examples` returns; DIS's intermediate supervision, off in its script |
| MODNet | ZHKKKe/MODNet 28165a4 `src/trainer.py`: SGD 0.01, momentum 0.9, a tenth of the rate after each quarter of the run; the adaptation takes Adam 1e-5, betas 0.9 / 0.99, a constant rate | the batch of 16; the unpublished loader and augmentation |
| SANA | NVlabs/Sana edd85c3 `train_scripts/train_dreambooth_lora_sana.py`: `torch.optim.AdamW` at 1e-4, betas 0.9 / 0.999, decay 1e-4, clip 1, a constant rate; rank 4 | prior preservation, whose class pictures the caller adds as examples; the batch of 4, where the recipe steps on the batch `examples` returns |
| DeepFilterNet3 | Rikorose/DeepFilterNet 7b14b89 `df/train.py` under the release's `config.ini`: `AdamW(amsgrad=True)`, betas 0.9 / 0.999, clip 1; the rate warms from 1e-4 to 1e-3 over a fortieth of the run, then follows a cosine to 1e-6; the weight decay rises on a cosine from 1e-12 to 0.01 | the equalizer the release switches off, and the room responses, which the caller brings; the recipe steps on the batch `examples` returns |
| Laya | the release publishes no optimizer; a bias-corrected Adam with the global gradient norm clipped at 1, both this package's choice | none for dropout: the decision head's 0.1 (its two `TransformerEncoderLayer`s, `rl_common.py`) is off by default; `NFKMLXLayaNet.headDropout` applies it. The release's bfloat16 autocast (`amp_dtype`) is `precision: .bfloat16`, off by default |
| DeepLabV3 | torchvision 0.23.0 `references/segmentation/train.py` with the README's `deeplabv3_resnet50` command: SGD 0.02, momentum 0.9, decay 1e-4 on every parameter, the auxiliary head ×10, no clip; `PolynomialLR` at 0.9, no warm-up | the batch of 32 (4 on each of 8 GPUs) with `SyncBatchNorm`, where the recipe takes batches of two or more; every weight training, where the recipe's default `.head` freezes the backbone and leaves out the auxiliary term that only the backbone would feel |
| BiSeNet V1 | CoinCheung/BiSeNet 6b4b67a `tools/train_amp.py` with `configs/bisenetv1_city.py`: SGD 0.01, momentum 0.9, decay 5e-4 on parameters of more than one dimension, the fusion module and the heads ×10, no clip; `WarmupPolyLrScheduler`, 1,000 exponential warm-up steps from 0.1, then `poly` 0.9 | the fp16 autocast and its gradient scaler, which `precision: .float16` approximates, off by default; batches of 8 on each of 2 GPUs, each ranking its own pixels for the OHEM loss; every weight training, where the recipe's default `.allButBackbone` freezes the ResNet-18 |
| BiSeNet V2 | CoinCheung/BiSeNet c6d7405 `tools/train_amp.py` with `configs/bisenetv2_city.py`: SGD 0.005, momentum 0.9, decay 5e-4 on convolution weights, the five heads ×10, no clip; V1's `WarmupPolyLrScheduler`; every weight trained | the fp16 autocast and its gradient scaler, which `precision: .float16` approximates, off by default; the batch of sixteen 1024 × 512 crops, where the recipe takes batches of two or more |
| Silero VAD | snakers4/silero-vad v6.2.1 `tuning/tune.py` with `config.yml`: Adam 5e-4 over the decoder, no decay, no clip, a constant rate | batches of 128 padded clips; `audiomentations` at probability 0.4 and the eight-second crop, both the caller's data choices |
| PANNs tagger | audioset_tagging_cnn d2f4b8c `pytorch/main.py` and `finetune_template.py`: Adam 1e-3 with AMSGrad, no decay, no clip, a constant rate | mixup over pairs in the batch of 32; the frozen base's BatchNorm statistics, which the template's training mode updates and the recipe holds; the template's `fc_transfer` reads the embedding after its final dropout, where the retargeted `fc_audioset` reads it before |
| All-In-One | mir-aidj/all-in-one `training/`: timm's `RAdam` at 0.005, decay 0.00025 outside biases and one-dimensional parameters, clip 0.5 (`gradient_clip`) | the plateau schedule, which needs a validation set; the recipe holds the rate |
| hFT-Transformer | sony/hFT-Transformer 226992b `training/m_training.py`: Adam 1e-4, no decay, dropout 0.1; the trainer parses `-clip` and never applies it | the plateau schedule, which needs a validation set; the batch of 8, where the recipe steps on the batch `examples` returns |
| MarbleNet VAD | the release's `model_config.yaml` under NeMo 3.0: SGD 0.01, momentum 0.9, decay 0.001 added to the gradient, no clip; `PolynomialHoldDecayAnnealing` (5% warm-up, 15% hold, power 2) | — |
| FastSpeech2 | espnet/espnet f47519e `egs2/jvs/tts1/conf/tuning/finetune_fastspeech2.yaml`: Adam at 0.1 under Noam's schedule for a width of 384 and a warm-up of 4,000 updates, 8 batches an update, clip 1 | the forced aligner and WORLD's pitch tracker, whose output the caller brings; the release's dropout, off until `net.dropout` is set |
| Chatterbox (T3) | no training script is published: AdamW 1e-4, no decay, clip 1, a constant rate, and LoRA at rank 8, alpha 16, this package's choices | none: the dropout on the voice prompt's attention is the reference's 0.2 |
| Granite Speech | ibm-granite/granite-speech-models 19d8590 `notebooks/fine_tuning_granite_speech.ipynb`: AdamW 3e-5, no decay, clip 1, a warm-up over a fifth of the run and a linear fall to zero | the 32 examples an update averages, which `accumulationSteps` sets; the notebook's own instruction, where an example takes the prompt the backend writes |
| Voxtral | Deep-unlearning/Finetune-Voxtral-ASR fff34515 `train_lora.py`, a community recipe over transformers' `Trainer`: AdamW 5e-5, no decay, clip 1, a linear fall to zero; LoRA at rank 8, alpha 32 | the 8 examples an update averages, which `accumulationSteps` sets |
| Canary-1B-v2 | the release's `model_config.yaml`: AdamW, betas 0.9 / 0.98, decay 0.001, no clip, dropout 0.1, `spec_augment` | the rate and the schedule, which NVIDIA sets for training every weight: `referenceLearningRate` (5e-5) and `referenceSchedule(steps:)` give them, and adapters train at a constant 1e-4, this package's choice; the front end's dither |
| Parakeet-TDT | the releases' `model_config.yaml`: AdamW 1e-4 (v2) or 1e-5 (v3), betas 0.9 / 0.98, decay 0.001, a cosine to 1e-6, dropout 0.1 in the encoder and 0.2 in the transducer, `spec_augment` | the front end's dither; the encoder's batch statistics, which stay the release's |
| GTCRN | none published; a bias-corrected Adam at 1e-3, no clip, a constant rate, each this package's choice | — |
| NU-Wave 2 | `hparameter.yaml`: Adam 2e-4, betas 0.9 / 0.99, epsilon 1e-9, no clip, a constant rate | the random Chebyshev type I pre-filter on the narrow-band copy; `trainingPair` band-limits with the package's windowed-sinc resampler |
| Conv-TasNet | asteroid's Libri2Mix recipe: Adam 1e-3, clip 5 | the halve-on-plateau schedule and early stopping, which need a validation set; the recipe holds the rate |
| Denoiser | facebookresearch/denoiser 8afd7c1 `train.py` and `launch_dns.sh`: `torch.optim.Adam` 3e-4, betas 0.9 / 0.999, no decay, no clip, a constant rate; L1; the reverb on every batch and a shared one-second shift (`NFKMLXDenoiserAugmentation.dns`) | the augmentations, off by default; `.dns` and `.valentini` turn on each launch script's set. The batch of 128 ten-second clips (`NFKMLXDenoiser.referenceBatchSize`, `referenceSegmentSeconds`); the recipe steps on the batch `examples` returns |
| Demucs v2 | facebookresearch/demucs `v2` branch 64ed2cb `train.py` and `__main__.py`: `torch.optim.Adam` 3e-4, betas 0.9 / 0.999, no decay, no clip, a constant rate; L1 against the stems trimmed to the middle of the estimate; a one-second crop, sign then channel flips, a gain in 0.25 to 1.25, and a remix in groups of four (`NFKMLXDemucsAugmentation.demucsV2`, on by default) | the loader's tempo and pitch change (`--repitch` 0.2 through the `soundstretch` program), which runs on the caller's data. The batch of 64 ten-second clips (`NFKMLXDemucs.referenceBatchSize`, `referenceSegmentSamples`); the recipe steps on the batch `stems` returns |
| HT Demucs | demucs 4.0.1 `solver.py` and `train.py`'s `get_optimizer`, with each release's recorded `training_args`: `htdemucs` from the `mmi` grid, Adam 3e-4, no decay, no clip, every augmentation; `htdemucs_ft` from `mmi_ft`, AdamW 1e-4 with 0.05 decay on the cross-transformer's group alone, clip 5, a crop shared by an example's stems and both flips, one stem weighted 1 (`NFKMLXHTDemucsTrainingRecipe`); the transformer's dropout 0.02 | the tempo and pitch change, as for Demucs v2. The batch-level EMAs (0.9995, 0.9999), which only choose the best checkpoint against a validation set. `htdemucs_6s`'s D-Adaptation optimizer (`dadam`), which the public solver does not build. The batch of 32 or 8 ten-second clips (`batchSize`, `segmentSeconds`); the recipe steps on the batch `stems` returns |
| FRCRN | ClearerVoice-Studio 6b3774d `train.py` and `FRCRN_SE_16K.yaml`: `torch.optim.Adam` 1e-3 with an L2 decay of 1e-5 outside the biases (`get_params`), clip 10, a constant rate; batches of 4 accumulated to 12 | the halve-on-plateau schedule, which needs a validation set; the recipe holds the rate. Accumulation is `accumulationSteps: NFKMLXFRCRN.referenceAccumulationSteps`, off by default, and the clip applies once per update, to the averaged gradient, where the reference clips each batch's |
| MossFormer2 SE | ClearerVoice-Studio 6b3774d `train.py` and `MossFormer2_SE_48K.yaml`: `torch.optim.Adam` 5e-4, no decay, clip 10, a constant rate; batches of 4 four-second clips accumulated to 8; the fbank dithered at 1.0 | the halve-on-plateau schedule, which needs a validation set; the recipe holds the rate. The dither is `dither: NFKMLXMossFormer2Factory.referenceDither` and accumulation `accumulationSteps: NFKMLXMossFormer2Factory.referenceAccumulationSteps`, both off by default; the clip applies once per update, to the averaged gradient, where the reference clips each batch's |
| Basic Pitch | `basic-pitch` `train.py`: Keras `Adam` 1e-3 (`NFKMLXKerasAdam`), no clip, the `UnitNorm` kernel constraint after each update | the halve-on-plateau schedule (`ReduceLROnPlateau`), which needs a validation set; the recipe holds the rate |
| YOLO, every generation | ultralytics `optimizer=auto` for a run under 10,000 updates: AdamW at `round(0.002 · 5 / (4 + classes), 6)`, decay `0.0005 · batch · accumulate / 64` on convolution weights alone, clip 10; the per-epoch linear schedule with its warm-up (`NFKMLXLearningRateSchedule.ultralytics`); `ModelEMA` kept | the 64-image nominal batch is `nominalBatchSize: NFKMLXYOLO.referenceNominalBatchSize`, off by default, and `NFKMLXYOLOGenerations.fineTune` does not take it; mosaic and jitter augmentation are the caller's |
| Depth Anything V2 metric | DepthAnything/Depth-Anything-V2 a561b84 `metric_depth/train.py`: `torch.optim.AdamW`, betas 0.9 / 0.999, decay 0.01, the encoder at 5e-6 and the head at 5e-5; no clip; the per-iteration poly schedule at power 0.9 (`NFKMLXDepthAnything.referenceSchedule(steps:)`); the coin-flip mirror (`mirrors:`, off by default) | the Hypersim and Virtual KITTI loaders' resize and crop to 518, the caller's data choices; the batch of 2 a device (`NFKMLXDepthAnything.referenceBatchSize`) |
| Colorizer ECCV-16 | richzhang/colorization a1642d6 `caffe` branch, `solver.prototxt`: Caffe's Adam 3.16e-5, momenta 0.9 / 0.99, delta 1e-8 on the uncorrected root, L2 decay 1e-3 on every convolution blob (`NFKMLXKerasAdam(l2:)`); ×0.316 at 215,000 and 430,000 of 500,000 iterations (`NFKMLXColorizer.referenceSchedule(steps:)`); the normalizations and the readout held, the normalizations on batch statistics (`NFKCaffeBatchNorm`) | the 176-pixel crop and mirror, the caller's data choices; the batch of 40 (`NFKMLXColorizer.referenceBatchSize`) |
| Colorizer SIGGRAPH-17 | richzhang/colorization-pytorch 66a1cb2, `train_siggraph.sh`'s regression phase: `torch.optim.Adam` 1e-5, betas 0.9 / 0.999, no decay, no clip, a constant rate; the hint sampler at `--sample_p 0.125` (`hintSeed:`) | the classification phases, which train `model_class`, a head the port does not carry; the 176-pixel crop and mirror, the caller's data choices; the batch of 25 (`NFKMLXSiggraphColorizer.referenceBatchSize`) |
| RIFE v4 | hzwer/Practical-RIFE's v4.15 training code (`RIFE4.15`, linked at bbfd2ea): `torch.optim.AdamW` at a peak of 1e-4, decay 0.01 on every parameter, clip 1; `get_learning_rate`'s 2,000-update linear warm-up then a half cosine to zero, plus 1e-7 (`NFKMLXRIFEv4.referenceSchedule(steps:warmupSteps:)`); the batch doubled by its mirror (`mirrors:`, on by default); the block scales drawn per update (`scaleSeed:`); the target encoder's 1% moving average after each update | `dataset.py`'s 448-pixel crop, resize, flips, and frame swap, the caller's data choices; the batch of 8 (`NFKMLXRIFEv4.referenceBatchSize`) |
| Stable Diffusion 1.5, 2.1, and 1.5 Inpainting | diffusers 6edb1d8 `train_text_to_image_lora.py` and `train_dreambooth_inpaint_lora.py`: AdamW 1e-4, decay 0.01, clip 1, a constant rate; LoRA rank 4, alpha 4, Gaussian, on `to_q`, `to_k`, `to_v`, and `to_out.0` | the inpainting trainer's own rate, 5e-6, which `learningRate:` takes; its prior preservation and its text tower's adapters; `--random_flip` and the random crop, which the caller chooses per picture |
| IP-Adapter | tencent-ailab/IP-Adapter 62e4af9 `tutorial_train.py`: AdamW 1e-4, decay 0.01, no clip, a constant rate; the image, the caption, or both left out at 5 % each | the random crop and the batch of 8, the caller's data choice |
| Marigold | prs-eth/Marigold 2bfbdea `marigold_depth_trainer.py`: Adam 3e-5 under `IterExponential`, no clip, multi-resolution noise at strength 0.9, 32 pictures an update, the whole UNet | LoRA by default, at diffusers' rank 4 and 1e-4; `.everything` takes the trainer's level and rate; the schedule the release samples on, where the trainer's own ends without signal |
| Stable Diffusion ×4 upscaler | Stability-AI/stablediffusion cf1d67a `ddpm.py` and `x4-upscaling.yaml`: AdamW 1e-4, a constant rate, the whole UNet | LoRA by default; how the small pictures are made, which the code does not publish: a bicubic reduction, or the caller's own |
| BiRefNet | ZhengPeng7/BiRefNet 0dcc783 `train.py` and `config.py`: AdamW at a decay of 0.01, 1e-4 or 1e-5 by the task times the square root of a quarter of the batch, a constant rate, no clip, the whole network | a frozen backbone by default; the closing passes run only when asked; the crop and the synthesized backgrounds, which `config.py` switches off; the recipe steps on the batch `examples` returns |
| Robust Video Matting | PeterL1n/RobustVideoMatting 53d74c6 `train.py` and `documentation/training.md`: Adam, no decay, no clip, a constant rate a group for each of the four stages (`NFKMLXRVMStage`), 2e-4 down to 1e-5 | the redrawn size of each batch, which the caller's clips set; the batch of 4 clips |
| RAFT | princeton-vl/RAFT 2888e15 `train.py` with `train_standard.sh`: AdamW at a peak of 4e-4 on the first stage, 1.25e-4 on the next two, and 1e-4 on the last, clip 1; a one-cycle over the run plus 100 updates that rises for its first twentieth, then falls in a line | each stage's own range of resizing: the examples draw the Sintel stage's; the recipe steps on the batch `examples` returns |
| RetinaFace | biubug6/Pytorch_Retinaface b984b4b `train.py` and `cfg_mnet`: `torch.optim.SGD` 1e-3, momentum 0.9, weight decay 5e-4 on every parameter, no clip; ×0.1 at epochs 190 and 220 of 250 (`NFKMLXRetinaFace.referenceSchedule(steps:)`) | `preproc`'s random crop, color distortion, mirror, and 640-pixel resize, the caller's data choices; the batch of 32 (`NFKMLXRetinaFace.referenceBatchSize`) |
| RT-DETR | lyuwenyu/RT-DETR, each release's configuration: its AdamW groups and freezing (`referenceRecipe(for:)`), clip 0.1, RT-DETRv2's 2,000-update linear warm-up, a constant rate otherwise; the weight average kept | photometric distortion, zoom-out, IoU crop, and flips, the caller's data choices |
| RF-DETR and RF-DETR segmentation | roboflow/rf-detr 42e92b9, the `rfdetr` package: AdamW 1e-4, decay 1e-4, the decoder at 0.7 of the rate and the backbone falling by 0.8 a block; clip 0.1; a constant rate; the weight average kept, decay 0.993 | the batch of 4, where the recipe steps on the batch `batches` returns |
| ViTPose | ViTAE-Transformer/ViTPose c050ed2, the COCO ViT-B configuration and `LayerDecayOptimizerConstructor`: AdamW 5e-4, betas 0.9 / 0.999, decay 0.1 except on biases, normalizations, and positions, each layer at 0.75 of the next one's rate, clip 1, 500 updates of warmup from a thousandth, the rate cut tenfold at 170 and 200 of 210 epochs, stochastic depth to 0.3 | the batch of 64 on each GPU; one shift of a person's box for the whole run, where the recipe draws one for each example |
| SimpleBaseline | microsoft/human-pose-estimation.pytorch 49f3f44 `lib/utils/utils.py get_optimizer` and the COCO ResNet-50 configuration: `torch.optim.Adam` 1e-3, no decay, no clip, the rate cut tenfold at 90 and 120 of 140 epochs | the batch of 32 on each GPU |

**Per-model status lives in the ledger.** [mlx-customization-ledger.md](mlx-customization-ledger.md)
carries one row per model entry with its outcome, its level, whether the path is reachable, and the
reference file that decides it. A session picking up a model reads its row first. A session shipping
a recipe updates that row along with the model's entry and the parity checklist's listings. The
counts below are the ledger's, over its 191 rows.

| Outcome | Rows |
| --- | --- |
| `ships` | 126 |
| `trainable`, no recipe yet | 0 |
| `offline` | 41 |
| `uncertain`, a reference is unread | 0 |
| `untrainable` | 22 |
| Shared infrastructure, no objective of its own | 1 |

**Gaps against this rule.** These are package-level rather than per-model:

- No general text data adapter (tokenize, template, mask) exists. The response-masked SFT objectives
  are TranslateGemma's (`NFKMLXTranslateGemmaObjective`, over
  `promptTokens(text:sourceCode:targetCode:)`) and `NFKMLXCausalLanguageObjective`, whose example
  carries its prompt's length. Audio
  adapters exist per recipe: GTCRN's noisy and clean pairs, the denoiser's augmentations, FRCRN's `speechLevelNormalized`, MossFormer2 SE's `features` with its dither, Depth Anything V2's `trainingInput` and mirror, the colorizers' `trainingExample`s, RIFE v4's mirrored triplets, NU-Wave 2's `trainingPair`, and Basic
  Pitch's `trainingExample(s)`, which cuts a recording and its notes into windows and targets.
- A public builder is not evidence of a training path: Qwen4-Exp and Mamba-2 have fully public
  builders and are offline on size. Feasibility and reachability are separate questions.
- `NFKMLXTrainer` checkpoints optimizer state only for an `NFKMLXResumableOptimizer`: mlx-swift's own
  `Adam`, `AdamW`, and `SGD` keep theirs where a checkpoint cannot read it, so a checkpoint that names
  an optimizer-state file refuses them. Every recipe's reference optimizer is resumable. Half precision
  runs every operation of the forward in the half type, where a PyTorch autocast chooses per operation,
  so a bf16 or fp16 run follows its reference closely and not exactly.
- `NFKMLXLoRA` adapts `Linear` only, never `Conv2d` or the expert switch layers, and only through
  `@ModuleInfo` properties.

- `NFKMLXFineTune` — the sequence every recipe runs, hoisted out of the recipes that were writing it
  by hand. `run(_:freezing:optimizer:reference:referenceSchedule:steps:…)` freezes, takes the caller's
  optimizer or builds the reference's, resolves the schedule, and calls `NFKMLXTrainer.train`. Three
  of those four steps are places a recipe has already been wrong, which is the argument for writing
  them once.
  - **Freezing runs before the optimizer is built**, so a frozen parameter carries no optimizer state.
    Building the optimizer first gives it state for the whole model, which costs the memory the run
    was frozen to save and reports nothing. The freezing closure may throw, because a LoRA policy
    installs its adapters there and throws when its predicate matches no layer; the error ends the
    run before the optimizer is built or a step is taken (Sa2VA's `prepare`, Florence-2's adapter).
  - **The schedule resolves against the CALLER's optimizer, not the recipe's.** A caller who passed
    an optimizer chose its rate, so the trainer runs it with no schedule; a caller who passed none
    gets the reference's schedule. Passing the recipe's own reference optimizer into that decision
    makes every run constant-rate, and nothing reports it. The two parameters are separate for exactly
    that reason, and `testACallersOptimizerHoldsItsRateAgainstTheReferenceSchedule` pins it.
  - **Holding a caller's rate means applying no schedule, not a constant one.** `NFKMLXLearningRateSchedule.resolved`
    answers `.constant` there, and the trainer asks any scheduled optimizer for a single rate per
    group, which Adafactor does not have: a caller's Adafactor threw `unsupportedConfiguration` from a
    recipe that never scheduled it. `run` passes nil instead, which holds the rate the same way and
    works with every optimizer (`testACallersOptimizerWithNoSingleRateRunsWithoutASchedule`).
  - **A recipe's seed seeds the draws that carry no key (2026-11-22).** `run(…seed:)` runs the freezing
    and the loop under a `RandomState` seeded with it, so the adapters' `lora_a` and any dropout mask
    repeat across processes, as the reference trainers' `set_seed` makes them. A recipe that takes a
    `seed` passes it: LTX-2, LTX-Video, Wan, Wan Animate, FLUX 3 Image Klein, Stable Audio, and both TRELLIS
    flows. A recipe with no `seed` leaves nil, and its adapters follow MLX's global state, which mlx-swift
    seeds from the clock.
    The released LTX-2.5 and Wan steps drifted from step 2 on until the seed reached the adapters
    (`mlx-runtime-gotchas.md`, "A draw without a key is seeded from the clock"). The LTX-2, Wan, and
    Stable Audio tests `testTheSeedFixesTheAdapters…WhateverTheGlobalRandomState` train one network
    from two global states and require equal losses and adapters; Stable Audio's runs with LoRA dropout.
  - **The reference optimizer is built lazily**, so a recipe whose reference walks the parameter tree
    (SAM 2's layer decay, SegFormer's norm exemptions) does not pay for it when the caller supplied
    one.
  - What stays in the recipe is what a caller reads: the example tuple, the objective's call shape,
    the knobs the reference exposes, and the preconditions. The recipe keeps its own public signature.
  - **No trainable-model protocol (decided 2026-09-25).** The shared contract is the minimum shipped set
    above, and `run` is the one generic fine-tune. A Swift protocol would have to state a builder, an
    example type, and an objective, and the recipes agree on none of the three. The builders take
    `variant:`, `classCount:`, `release:`, `directoryURL:`, or a `configuration`. Most recipes
    are static over a net, and a few live on a built model that holds its tokenizer or embedder. Each
    example is the model's own shape. A protocol over them needs associated types, which erase to
    nothing a caller could use and which Objective-C cannot see, so it would add conformances without
    removing code. What the protocol was meant to guarantee is enforced where it can be checked: `run`
    owns the sequence, and each recipe's tests cover its builder, freezing, objective oracle, and round
    trip.
  - It serves both recipe shapes. A static recipe takes a net (`NFKMLXSegFormer.fineTune`); an
    instance recipe lives on a built model that holds the tokenizer and release directory and takes
    `[Example]` (`NFKMLXLaya.fineTune`). `run` takes the net and closures, so either composes with it.
  - Every recipe runs through it. The ones that show its forms: `NFKMLXSegFormer`, `NFKMLXVJEPA2`, `NFKMLXTrOCR`,
    `NFKMLXTableTransformer`, `NFKMLXFlorence2`, `NFKMLXSa2VA` (one internal `run` serving the InternVL,
    Qwen-VL, and LLaVA overloads, over five or six arrays a step), `NFKMLXSAM2`, `NFKMLXSAM3`, the
    Cosmos Tokenizer, `NFKMLXZeroDCE`, `NFKMLXWhisper`, the CLIP probe, both Laya recipes, the two
    Open-Jev recipes, the translators (one internal recipe in `NFKMLXTranslationTraining` serving
    Marian, M2M-100, and MADLAD-400), `NFKMLXTranslateGemma`, the Granite and Nemotron hybrids, the dense Qwen, Qwen3.5 hybrid, and
    Gemma 3 decoders, and the Qwen3-VL embedding adapter and reranker head. `run` has the trainer's three forms: `batch:` for an input and a target,
    `sample:` for an unlabeled step (SAM 3, whose targets travel beside the batch, the Cosmos
    Tokenizer's reconstruction, and the instance recipes that index their own encoded examples), and
    `arrays:` for any count. A recipe with no freezing policy passes an empty closure (Zero-DCE, the
    CLIP probe). A recipe that takes no caller optimizer passes `optimizer: nil`, so its reference
    optimizer always runs and the caller's `learningRateSchedule` still overrides the reference's
    (Laya, Open-Jev, Qwen3-VL retrieval). `NFKMLXFineTuneTests` pins the rules directly.
- `NFKMLXTrainer` — the supervised and zero-reference training loop, for customizing a shipped model
  on a consumer's own data, in the app. Three entry points (`batch:loss:` with a target,
  `sample:loss:` without one, `arrays:loss:` for any count) share a private loop. The loop evaluates
  each step's arrays before the gradient's trace, so the backward stops at them: an array drawn without a
  key carries every unevaluated split of MLX's global random state, and mlx's recursive `vjp` overflowed
  the stack on that chain in the whole-class TRELLIS run (`mlx-runtime-gotchas.md`, "A backward overflows
  the stack over an input drawn after many unevaluated draws"). The loop clips
  gradients, accumulates batches into updates, and computes in float32 or half precision. It reports
  each step to an observer that can end the run. It writes periodic checkpoints, with the optimizer's
  state when asked. The toolkit owns the loop, the caller owns the loss, mirroring
  `NFKMLXModuleBackend`. Which parameters train is set by **freezing** the rest before calling in —
  `valueAndGrad` differentiates only `trainableParameters()`, so a frozen backbone costs neither
  gradients nor optimizer state, which is what makes on-device fine-tuning viable at all. Adds the
  `MLXOptimizers` product.
  - **Output is input**: `NFKMLXWeights.save` writes a plain safetensors that the model's existing
    `backendWith…weightsURL:` factory loads, so a customized model needs no separate route. The file
    records its layout in metadata (`inferkit.layout`), and `NFKMLXWeights.loadCheckpoint` reports
    `needsConvTranspose` so a `loadWeights` **skips** its PyTorch transpose for a fine-tuned file.
    Skipping rather than inverting is what keeps the models whose transpose is not the common one
    correct (SAM's `up1`/`up2` use `transposed(1,2,3,0)`, Whisper handles 3-D Conv1d). Every model
    reads through `loadCheckpoint`, and every transpose in a loader is gated on the flag — including
    the branches keyed on a name rather than a rank (LaMa's `up.`, Demucs's and Conv-TasNet's 3-D
    transposed convolutions). An ungated loader double-transposes a fine-tuned file and loads silently
    wrong weights. The readers in `NFKMLXReleaseWeights` return arrays without the flag, so a loader over a
    release directory that transposes asks `NFKMLXReleaseWeights.needsConvTranspose(inDirectory:)` first.
    A loader that also renames or folds a release's tensors (Kokoro splits one LSTM and norm index into
    two, Mimi folds its codebooks and flips its transposed kernels) applies a saved file as it is.
    `NFKMLXWanBlockedLoad.load` asks for the Wan transformers that load through it, held, streamed, or packed,
    so a caller passes the release's `rename` and `adapt` unchanged.
    `NFKMLXCheckpointRoundTripTests` saves and reloads through each model's own loader,
    and removing one gate makes it fail with a transposed shape rather than a bad number.
  - **A frozen normalization stays in evaluation mode; a frozen dropout drops.** `train(true)` sets the
    flag on every module in the tree and freezing does not touch it, so a frozen `BatchNorm` normalizes
    with the batch's own mean and variance and folds them into the running statistics it was released
    with. A head-only run over a pretrained convolutional backbone would therefore change what the
    frozen backbone computes and overwrite its statistics from batches of one or two examples, and
    `NFKMLXWeights.save` writes those statistics into the checkpoint, so the damage outlives the run.
    `enterTrainingMode` returns every module that keeps running statistics and has no trainable
    parameter to evaluation mode. Every other module trains, so a dropout or drop path in a frozen
    encoder drops, as a PyTorch reference that freezes by `requires_grad_(False)` and calls
    `model.train()` runs it (`testAFrozenEncoderStillDropsButKeepsItsStatistics`). A reference that
    also calls `.eval()` on its frozen part (NeMo's `freeze()` does) differs; no shipped recipe
    freezes a part that holds dropout under such a reference.
    `testAFrozenNormalizationKeepsItsReleasedStatistics` and
    `testAFrozenNormalizationNormalizesWithItsReleasedStatistics` fail without the return to evaluation
    mode, and `testAnUnfrozenNormalizationStillUpdatesItsStatistics` stops the rule from over-applying.
  - **Running statistics never train.** MLXNN's `BatchNorm` freezes `running_mean` and `running_var`
    when it is built, but a parent's recursive `unfreeze()` walks the tree with its own visitor and
    never calls the child's `unfreeze` override, so the statistics come back into the trainable set.
    Their gradient is zero, and a plain step leaves them alone, but a decoupled weight decay shrinks
    them every step and the optimizer carries state for them. YOLO and RT-DETR re-froze them in their
    own freezing closures; SegFormer's decode head did not, so its fuse normalization's statistics took
    AdamW's decay. `NFKMLXTrainer.freezeHeldState` freezes every leaf module's `running_mean` /
    `running_var`, and every array of a quantized layer, after the recipe's freezing and before the
    loop, so the rule holds for every recipe (`testARecursiveUnfreezeLeavesTheStatisticsOutOfTheWeightDecay`,
    `testARunOverAnUnfrozenQuantizedNetworkTrainsTheRest`). A thawed quantized layer is worse than a
    thawed statistic: MLX aborts the process when asked for the gradient of a packed weight.
    `NFKMLXLoRA.merge` applies the same freezing after it unfreezes the model, and
    `NFKMLXLoRA.trainableParameterCount` leaves the held arrays out of its count. A module of the
    package's own that keeps statistics overrides `noGrad()` instead, which is what the trainable filter
    reads, so the rule also holds outside the trainer (`NFKBasicPitchBatchNorm`).
  - **A weight constraint runs after every update.** `train(…constraint:)` and
    `NFKMLXFineTune.run(…constraint:)` take a closure that projects the model after the optimizer's
    update and before the step is evaluated, checkpointed, or reported. It is where a Keras
    `kernel_constraint` belongs, which Keras applies after `apply_gradients` whatever the optimizer, so
    it applies to a caller's optimizer as well as the reference's. Basic Pitch's `UnitNorm` is the
    first user.
  - **A wide convolution's input gradient is computed in slices.** mlx 0.32.2's GPU backward of a
    stride-1 convolution with a kernel axis above 16 taps returns a wrong input gradient
    (`mlx-runtime-gotchas.md`). `NFKMLXTrainer` swaps every such MLXNN convolution for
    `NFKMLXGradientSafeConvolution`'s sliced subclass for the length of a run and restores the originals
    after, so every recipe trains on the right gradient and inference is untouched. A recipe test that
    computes gradients with `valueAndGrad` directly installs the swap itself.
  - A run over a model with no trainable parameter left throws `NFKMLXError.nothingToTrain` rather
    than reporting a loss curve for an update that changes nothing. A LoRA predicate that matched no
    layer leaves exactly that state, and `apply`'s return count is easy to ignore.
  - `NFKMLXTrainingCheckpoint` clamps `everySteps` to at least one: the loop writes on
    `(step + 1) % everySteps`, which traps on zero.
  - Writes are atomic (scratch file then replace), because a periodic checkpoint overwrites the only
    copy of a run's progress. A non-finite loss throws `NFKMLXError.trainingDiverged` **before** that
    step can reach a checkpoint, so divergence cannot replace good weights with ruined ones.
  - `clipGradientNorm` runs through `bounded(_:maxNorm:)`, which sanitizes before it clips. A
    gradient set can be entirely finite while the sum of its squares is not — 3e20 is an ordinary
    `Float` and its square is not — so a directly computed norm comes back infinite, `maxNorm/∞` is
    zero, and the whole update is scaled to nothing; the optimizer then builds its moments from zeros
    and later steps produce non-finite parameters while the loss stays finite throughout, so the
    divergence guard never fires. Non-finite entries are zeroed first, then the norm is taken relative
    to the largest magnitude present. Reported by RVC-MLX from a real run, pinned here by
    `testAGradientWhoseSquaresOverflowIsStillScaledToTheNorm`.
  - **A run resumes with its optimizer's state.** `NFKMLXTrainingCheckpoint(url:everySteps:optimizerStateURL:resumes:)`
    writes the optimizer's state and the completed-update count beside the weights, and a run given
    the same checkpoint with `resumes` continues at the next update, with the schedule, the batches,
    and the observer's indices where they would have been (`testARunResumedWithItsOptimizerStateMatchesTheUninterruptedRun`).
    A weights-only checkpoint restarts Adam's moments at zero, which makes the first resumed updates
    several times too large. The state file also holds the random state the run draws from, so dropout masks continue: a
    run's own state when it is seeded through `NFKMLXFineTune.run(seed:)`, and MLX's global state otherwise
    (`testASeededRunResumedFromItsFilesContinuesItsDropoutMasks`, `testAnUnseededRunResumedFromItsFilesContinuesItsDropoutMasks`).
    Resuming an unseeded run therefore sets the global state for the whole process, and a draw made elsewhere follows it.
    A file without the state resumes with whatever masks the process draws. A caller that wraps an unseeded run in
    its own `withRandomState` keeps that state itself; the file holds the global one.
    A loss that adds terms held in a dictionary sorts them first. Swift orders a dictionary by its storage's address, so the
    same terms add in another order in the next step or process, and the total's last bits follow
    (`NFKMLXRTDetrObjective.loss`).
    What a recipe keeps between steps in its own closures is an `NFKMLXCarriedState`, passed to the internal
    `NFKMLXFineTune.run(_:carrying:)`: a name, the arrays to write, and how to read them back. The trainer
    writes each under `inferkit.carried/<name>/` in the state file and restores it before the first step. Carried
    today: the weight average (YOLO, YOLO generations, RT-DETR, RF-DETR, SGMSE and StoRM, SwinIR and HAT, the Cosmos
    tokenizer), the seeded augmentations and time masks (AdaIN, the denoiser, NAFNet, Demucs and HT-Demucs, wav2vec 2.0,
    W2V-BERT), the passes Robust Video Matting has reached, the copy a MODNet adaptation keeps, and a float16 run's
    loss scale. The average's `updated` runs before the write: an observer runs after it, so an average kept there would lose an
    update at each stop. A file without the average is refused, since the average would restart from the resumed run's
    starting network; a file without any other part resumes as it did before. A draw that is a function of the seed and
    the step carries nothing, and is the better design for a new recipe. The helper's `uncarried:` control takes the
    state out of the file and asserts that the comparison notices.
    mlx-swift's `OptimizerBase` keeps its state internal and unkeyed, so the
    reference optimizers are the package's own: `NFKMLXAdam` and `NFKMLXSGD` compute what mlx-swift's
    `Adam`, `AdamW`, and `SGD` compute, bit for bit (`testTheResumableOptimizersComputeWhatMLXSwiftsDo`),
    and the Keras, RAdam, fairseq, and AMSGrad forms keep their state by parameter path. A
    `MultiOptimizer` saves each group under its index.
  - **Validation runs in evaluation mode.** `NFKMLXTrainer.validating(_:every:evaluate:report:observer:)`
    is an observer that scores the model every `every` updates with dropout off and BatchNorm on its
    running statistics, returns training mode as the trainer set it, and ends the run when `report`
    returns false (`testValidationScoresInEvaluationModeAndCanStopTheRun`).
  - **Half precision keeps float32 masters.** `NFKMLXTrainingPrecision.bfloat16` and `.float16` run the
    forward and backward on a half-precision copy of the trainable parameters, of the frozen ones, and
    of the batch, and return the gradient to the float32 masters the optimizer updates. `.float16` adds
    `GradScaler`'s dynamic loss scaling: 65,536 to start, an overflowing update skipped and the scale
    halved, the scale doubled after 2,000 clean updates. `valueAndGrad` over an array closure
    differentiates its first argument alone unless `argumentNumbers` names the rest, which is how a
    first version trained the bias only (`testABFloat16RunComputesInHalfAndKeepsFloat32Masters`).
    A normalization in training mode holds its running statistics in float32, as autocast does, and each checkpoint and
    the finished network keep them as learned (`testAHalfPrecisionRunKeepsTheStatisticsItLearns`). They counted as frozen
    until 0.4.0, so every checkpoint put the starting ones back. `NFKMLXHalfFrozenParameters.followModes()` reads each
    normalization's mode before every forward and casts the statistics of one in evaluation mode, which reads them. A recipe
    that sets a mode itself does so in `arrays`, not in `loss`: a mode set inside the forward comes after the cast. A layer
    that reads its statistics in training mode, as RAFT's `NFKRAFTContextNorm` can, casts them to its input's type.
    `NFKMLXStagedReduction` sums a half-precision batch's statistics in float32, since MLX's GPU accumulates a sum in the
    input's own type and a 512-pixel picture's squares sum past float16's 65,504. A loss that averages over a picture sums
    in float32 for the same reason. Over six steps on 512-pixel pictures a bfloat16 run's statistics end within 9e-5 of the
    largest of float32's.
    A run holds the frozen float32 weights once beside their half-precision copy, 1.5 times their size
    (`testAHalfPrecisionRunHoldsTheFrozenWeightsOnce`). A base loaded at half precision is held once,
    at half the size, so an adapter run saves memory by loading it that way. The Objective-C entries of Stable
    Diffusion and IP-Adapter do: `NFKMLXStableDiffusionTrainingRunner.halve` converts what the run does not train,
    and a new IP-Adapter copies the released projections before that, in float32.
  - **An entry encodes its pictures without the buffer cache.** The trainer holds the cache at zero for its steps
    alone, so `NFKMLXTrainingEngine.withoutBufferCache` covers the encoding before them in Stable Diffusion,
    IP-Adapter, Marigold, and the ×4 upscaler.
  - **An update averages `accumulationSteps` batches.** Update `s` reads batches
    `s · accumulationSteps + k` for `k` in `0 ..< accumulationSteps` and averages their gradients, as
    transformers' `gradient_accumulation_steps` and mmengine's `accumulative_counts` do. `steps` counts
    updates. The schedule, the clip, the checkpoint, and the observer act once per update. The loss
    reported for a step is the mean over its batches. Each batch is evaluated before the next runs, so
    memory stays one batch deep.
  - **A recipe keeps a reference's weight average on request.** YOLO and RT-DETR keep their
    references' exponential moving average by default (`averagesWeights`), at decay
    `0.9999 · (1 − e^(−updates / 2000))`, and leave it in the network when the run ends. The Cosmos
    Tokenizer keeps cosmos-predict1's `EMAModelTracker` over the trainable parameters when
    `weightAverageDecay` is set.
  - **Accumulation follows a reference's rule when the rule is not a fixed count.**
    `NFKMLXGradientAccumulation` decides per batch whether it completes an update and whether the
    gradients sum or average. `.ultralytics(batchSize:warmupBatches:nominalBatchSize:)` is YOLO's
    trainer: summed gradients, an update when `ni − last ≥ accumulate`, with `accumulate` ramped over
    the warm-up and held at its last warm-up value after, rounded half to even
    (`testTheUltralyticsAccumulationUpdatesOnTheReferencesBatches`). Under one, `steps` counts batches
    and each `NFKMLXTrainingStep` reports whether it updated.
- `NFKMLXTrainingData` / `NFKMLXBatchSampler` — the app-data side of training. `tensor` / `batch` /
  `matte` / `labels` convert a consumer's `CGImage`s into what the trainer takes, reusing
  `NFKMLXImageBridge` so a training batch and an inference input are built identically. `labels`
  inverts the label-map convention the segmentation backends emit (`index / (classCount − 1)`), so
  a mask painted in an app and a mask a model outputs are the same encoding. A mixed-size batch throws
  rather than resizing: crop versus scale changes what the model learns, so the choice stays with the
  caller. `NFKMLXBatchSampler` draws reshuffled passes from a seed (SplitMix64 Fisher-Yates, matching
  the schedulers' repeatable-randomness idiom) — cycling a handful of examples in a fixed order lets
  the optimizer chase the sequence rather than the data.
- `NFKMLXCLIPProbe` / `NFKMLXCLIPProbeBackend` — a consumer's own image classifier over a frozen CLIP
  embedding, and the cheapest useful customization in the package. Because both towers stay frozen,
  `NFKMLXCLIP.embeddings(for:using:)` computes each embedding **once** and `trainProbe` then runs over
  cached vectors: a step is one 512-wide matrix multiply rather than a transformer forward. A contrastive
  fine-tune of CLIP itself is not a device workload (it needs large batches for negatives); a probe is.
  The backend emits `NSArray<NFKClassification *>` under the core key `NFKOutputClassifications`,
  softmaxed and ranked. A probe is a **separate small model**, so what it saves is a companion file
  rather than modified CLIP weights.
- `NFKMLXEmbeddingProbe` / `NFKMLXEmbeddingProbeBackend` — the probe itself, shared by every image
  embedder: `NFKMLXCLIPProbe` and `NFKMLXCLIPProbeBackend` are CLIP's names for it, and SigLIP 2 trains
  it over its pooled image embedding (`NFKMLXSigLIP2Probe.swift`), and Gemma 4 over the mean of a picture's
  or a recording's soft tokens (`NFKMLXGemma4Probe.swift`, which reads `NFKInputAudio` for a recording).
  `init(weightsURL:)` reads the width
  and class count from a saved file, which is what lets an Objective-C app install a Swift-trained probe
  (`NFKMLXSigLIP2 probeBackendWithProbeURL:labels:error:`). A model whose unloaded tower is built with
  zero placeholders embeds every input identically, so a weight-free probe test first asserts that its
  categories embed apart.
- `NFKMLXEmbeddingAdapter` / `NFKMLXEmbeddingRankingObjective` — the retrieval probe, shared by every
  text embedder: an identity-initialized linear map over the frozen embedding under sentence-transformers'
  `MultipleNegativesRankingLoss`. The Qwen3-VL embedder carries it under its own names, and
  `NFKMLXTextEmbeddingBackend` carries it for Qwen3-Embedding and EmbeddingGemma: `embeddings(for:)`
  encodes a corpus once without the adapter, `fineTune(adapter:…)` trains, and `loadAdapter(from:)`
  (`@objc loadAdapterFromURL:error:`) installs the result for every later embedding.
- `NFKMLXTranslationTraining` — the translators (OPUS-MT, M2M-100, MADLAD-400) adapt with LoRA on
  the decoder's query and value projections through `NFKMLXMarian.fineTune`, `NFKMLXM2M100.fineTune`,
  and `NFKMLXMADLAD.fineTune`, the encoder frozen. `NFKMLXTranslationObjective` is teacher forcing
  (target shifted right behind the start token, mean cross-entropy over every target position), the
  reference's `labels=` loss; measured on released weights within 3e-5 for all three
  (`mlx-models-translation.md`). The round trip goes through `network(directoryURL:)` and
  `translator(net:directoryURL:)`.
- `NFKMLXWhisperTraining` — domain adaptation for speech (jargon, accents, recording conditions), and
  the recipe LoRA exists for. `NFKMLXWhisperObjective` is teacher forcing: the decoder sees the whole
  target sequence at once and each position is scored on the next token, so a step is one forward pass
  rather than one per token. `loss(logits:tokens:)` is separable from the forward for the oracle, as in
  the other two objectives. Only `decoder.blocks.*.{query,value}` are adapted — the reference LoRA
  choice, and the encoder's audio features transfer across domains. `NFKMLXWhisper.spectrogram` pads or
  trims to the 30-second window, the single biggest accuracy factor in reaching reference parity. **`NFKWhisperAttention.query`/`value`/`out` gained `@ModuleInfo`** so they
  can receive adapters; the wrapper keys equal the property names, so checkpoints are unchanged.
- `NFKMLXGraniteTraining` — the first on-device language-decoder fine-tune, adapting Granite 4.0-H to a
  consumer's own text with LoRA on the attention query and value projections through
  `NFKMLXGraniteHybrid.fineTune`; the Mamba layers, the embeddings, and the feed-forward stay frozen.
  `NFKMLXGraniteObjective` is causal language-model teacher forcing (each position scored on the next
  token, mean cross-entropy over the `T − 1` shifted positions), the reference's `labels=` loss;
  `loss(logits:tokens:)` is separable from the forward for the oracle, as in the other decoder
  objectives. Measured against transformers' `GraniteMoeHybridForCausalLM` loss on the tiny dense
  config (`run_reference.py granite_hybrid_loss`) within 1e-3. The round trip goes through
  `network(weightsURL:configuration:)`, which reads the merged single-file checkpoint (the release
  itself is a directory). Granite gives only a minority of layers attention, so the LoRA target set is
  the reference's attention choice restricted to those layers; a run whose configuration is all-Mamba
  would adapt nothing, which `apply` reports rather than hiding.
- `NFKMLXNemotronTraining` — the Nemotron Nano 2 fine-tune, the same shape as the Granite one:
  `NFKMLXNemotronH.fineTune` adapts the attention query and value projections with LoRA, the Mamba
  layers, feed-forwards, embeddings, and `lm_head` frozen. `NFKMLXNemotronObjective` is causal
  language-model teacher forcing, `loss(logits:tokens:)` separable from the forward, measured against
  transformers' `NemotronHForCausalLM` loss (`run_reference.py nemotron_h_loss`) within 1e-3 (4.851059
  vs 4.8510590). The round trip goes through `network(weightsURL:configuration:)`. Nemotron's attention
  sits under each block's `mixer` (not `self_attn`), so the LoRA target predicate matches the `q_proj` /
  `v_proj` suffix; only the attention blocks carry those, a sparse subset of the layer array that
  `NFKMLXLoRA` reaches through its per-owner fallback.
- `NFKMLXLanguageTraining`, `NFKMLXHybridLanguageTraining`, `NFKMLXGemma3Training` — the dense decoder
  (Qwen3, Qwen2.5, Llama, Mistral), the Qwen3.5 hybrid, and Gemma 3, each LoRA-adapted at 4B and under
  through `fineTune` on its builder type. They share `NFKMLXCausalLanguageObjective`, the `labels=` loss
  of transformers' `*ForCausalLM`; an example is `(tokens, promptLength)`, and the prompt's tokens are
  not scored, the reference with those labels -100. The trainer carries the prompt length as an array
  beside the tokens and the loss selects the scored tokens by weight, so the selection is one
  computation whatever the length. Measured against transformers 5.16's `Qwen3ForCausalLM`,
  `Qwen3_5ForCausalLM`, and `Gemma3ForCausalLM` (`run_reference.py qwen3_loss`, `qwen3_5_loss`,
  `gemma3_loss`) masked and whole, on identical logits within 1e-5 and through this package's forward
  on the reference's recorded weights within 1e-4 (logits within 1.5e-8, 7.7e-7, 1.5e-6). The LoRA
  targets are PEFT's defaults (`q_proj`, `v_proj` for `qwen2`, `qwen3`, `llama`, `mistral`, and
  `gemma3_text`); PEFT names none for `qwen3_5`, so the hybrid takes the target set of the adapter
  released for it (Open-Jev on Qwen3.5-2B: every attention projection plus `in_proj_qkv` and
  `out_proj`), which reaches the three layers in four that carry no attention. The dense recipe refuses
  a paged mixture of experts, whose experts are read from disk. The round trip reloads the merged file
  through `network(weightsURL:configuration:)`; `backend(network:directoryURL:)` (dense, hybrid) and
  `NFKMLXGemma3.backend(model:)` over `model(decoder:directoryURL:)` serve the adapted decoder with its
  release's tokenizer and template.
- `NFKMLXEagle3Training` — an EAGLE-3 draft trained against its frozen target with speculators 0.10.0's
  recipe: three unrolled steps scored by the forward KL to the target's draft-vocabulary distribution,
  `torch.optim.Muon` over the matrices and AdamW over the norms. The target runs inside each step, so the
  supervision costs one target forward per example and is not stored. Measured against speculators'
  `Eagle3DraftModel` (`run_reference.py eagle3_loss`, loss 1.5056667 vs 1.5056664, gradients within
  relative 1.62e-6) and torch's Muon (`muon_steps`, relative 1.43e-6). The round trip saves a speculators
  release and reloads it through `NFKMLXEagle3Draft.load(directoryURL:precision:target:)`, the loader
  behind `draftDirectoryURL:` and `NFKModelLoadOptionDraftModel`. A P-EAGLE draft trains on
  `NFKMLXPEagleObjective` instead: one parallel pass over conditional-on-distribution rows of the sequence,
  each depth reading the parallel-drafting token and the trained `mask_hidden`. Measured against speculators'
  `PEagleDraftModel` (`run_reference.py peagle_loss`; loss 1.4653606 vs 1.4653603, gradients within relative 1.46e-6).
- `NFKMLXLoRA` / `NFKMLXLoRALinear` — low-rank adaptation, for the models with no small head to train
  (CLIP, Whisper: adapting them means reaching into the attention blocks, and doing that fully needs
  optimizer state proportional to the whole model). `NFKMLXLoRALinear` **subclasses `Linear`**, which is
  what `update(modules:)` requires — a replacement must be assignable to the `@ModuleInfo` ivar's type,
  the same idiom `QuantizedLinear` uses. `apply(to:rank:alpha:dropout:where:)` does the tree surgery via
  `leafModules().flattened()`, then freezes everything and reopens only `lora_a`/`lora_b`; it returns
  the count, so a predicate that matched nothing is visible rather than silent, and it skips
  already-adapted layers. `apply` and `merge` throw: MLX's non-throwing `update(modules:)` wraps a
  `try!`, so selecting a layer stored in a plain property aborts the process. Both call the throwing
  variant and report `NFKMLXError.loRANotApplicable` naming the `@ModuleInfo` requirement. Each
  replacement goes in through its owning module (`NFKMLXModuleReplacement.place`), because MLX's
  `update(modules:)` rebuilds an array or a dictionary of modules from the entries an update names and
  drops the rest; a layer held directly in a container goes back with the whole container. The `B` factor starts at zero, so an adapted model produces exactly what it
  produced before training. `merge(into:)` folds each detour into its base weights (`Linear` computes
  `x·Wᵀ`, so the delta is `(A·B)ᵀ·scale`) and leaves plain layers: the saved file carries no adapter
  keys, so there is no adapter format and no second loading path.
  A selected `QuantizedLinear` becomes an `NFKMLXQuantizedLoRALinear` (QLoRA): a `QuantizedLinear`
  subclass holding the packed weight, its scales, and its biases frozen, with the detour cast to the
  input's type so the output keeps it. The gradient reaches the detour through `quantizedMM`, and equals
  a float adapter's over the dequantized weight (`NFKMLXLoRATests`). `NFKMLXTrainer.heldKeys` holds every
  array of a quantized module except an adapter's `lora_a`/`lora_b`. Two traps the subclass sidesteps:
  `QuantizedLinear.unfreeze` refreezes all of its own parameters when called on the layer itself, which
  would include the detour (the root's `unfreeze(keys:)` visits each module directly and never calls that
  override), and a `@ParameterInfo` array cannot be assigned, only replaced through `update(parameters:)`.
  `merge` still refuses a quantized model: merging a low-rank delta into a quantized base then
  requantizing rounds the delta away, so the training is discarded while the file loads without
  complaint. A run over a quantized base is its adapters: `adapterArrays(of:)` returns them under
  `<path>.lora_a`/`.lora_b`, and `loadAdapters(_:into:)` places them over a base adapted the same way,
  refusing a stray path or another rank. Both adapter kinds conform to `NFKMLXLoRAAdapter`.
- `NFKMLXSegFormerTraining` — the head-only recipe. A consumer rarely wants ADE20K's 150 classes and
  usually wants their own few, which is a decode-head problem: `NFKMLXSegFormerTrainable.decodeHead`
  (the default) freezes the four encoder stages, so the run's memory falls to the head's share.
  `NFKMLXSegFormer.network(weightsURL:classCount:)` drops the checkpoint's `classifier.*` when the
  class count differs and loads the rest with `strict: false` — not optional, because MLX's
  `update(parameters:)` adopts a checkpoint's shapes wholesale rather than validating them, so keeping
  it would silently restore the old class set. `NFKMLXSegFormerObjective` upsamples the stage-1 logits
  to the label resolution before cross-entropy, as the reference does, rather than downsampling the
  labels. The ImageNet input normalization moved into `NFKMLXSegFormerNet.normalized`, shared by
  `segment` and the objective: a fine-tune that normalized differently would optimize for a
  distribution the model never sees at inference, which is the bug four models here have already
  shipped. Reference parity: `NFKMLXSegFormerObjective.loss(logits:labels:)` is separable from the
  forward pass so the oracle can score identical logits, and matches transformers'
  `SegformerForSemanticSegmentation` loss (`run_reference.py segformer_loss`,
  `IK_PARITY_SEGFORMER_LOSS`). The default optimizer trains the decode head at 6e-4, ten times the
  encoder's 6e-5, as the configuration's `head` key sets, and follows its `poly` schedule after a
  1,500-step warm-up; the configuration does not clip.
- `NFKMLXZeroDCETraining` — the first customization recipe, and the template for the rest.
  Zero-DCE is zero-reference: the reference trains it with no ground truth, so a consumer
  customizes it from their own dark photos with nothing to annotate, which is the only kind of data an
  end user has. `NFKMLXZeroDCELoss` ships the four losses (exposure, color constancy, illumination
  smoothness, spatial consistency); `NFKMLXZeroDCEObjective` weights them, and its `wellExposedLevel`
  is the consumer-facing knob (preferred brightness). `NFKMLXZeroDCE.network(weightsURL:)` builds the
  trainable net; `fineTune` runs it. Reference parity: all four losses agree with the reference to
  float precision (`run_reference.py zero_dce_losses`, `IK_PARITY_ZERO_DCE_LOSSES`). A wrong loss is
  invisible in a fine-tune's output, so the oracle is the only check that catches it — the first
  implementation, written from the paper rather than the code, was wrong in all four. Three reference
  expressions that read like slips are reproduced deliberately and marked where they occur.

- **A training test cannot read a short run's loss.** The seed fixes the weights, not the gradients:
  MLX's backward pass is not reproducible on either device, and six steps on the GPU move the loss
  by less than the run-to-run spread moves it. Pin a run whose loss is asserted to the CPU with
  `NFKMLXDevice.perform(on: .cpu)`, or judge it by parameters that moved or by a run long enough
  that the progress dwarfs the spread. The measurements are in `mlx-runtime-gotchas.md`, and the
  consumer-facing write-up is in `Docs/mlx-runtime-hazards.md`. No single kernel is at fault: every
  layer alone is exact on both devices, so a fine-tune's instability is a property of the whole
  backward graph rather than of one operation to work around. The cause is
  MLX's buffer cache, by a mechanism that is not established. `NFKMLXTrainer` now holds the cache
  limit at zero for the duration of a GPU run, which is the only mitigation measured to fix a
  training loop: over 60 six-step runs the loss ended above where it started 8 times with the cache
  left alone, 4 times reclaiming it per step, and 0 times under the default policy. The parameter is
  ``NFKMLXTrainingCachePolicy`` and it costs 15% to 26% of throughput on a 23.6M-parameter stack,
  against 4.58 GB of buffers the run no longer holds. mlx core 0.32.0 fixes the defect. The
  package pins an mlx-swift commit that vendors core 0.32.5 (`InferKitMLX/Package.swift`). A training
  loop with the cache left on is unmeasured on that core, so the policy stays the default until that
  measurement is recorded. Do not pin a training run to the CPU: a CPU
  training-mode forward kills its process about one time in ten, in MLX's own convolution.

- **`testASeededRunTrainsDown` still fails occasionally, and the threshold is not the thing to
  change.** Observed 2026-09-21 in a full `swift test` run of the companion: twelve seeded steps went
  0.5203694 to 0.4844541, a ratio of 0.931 against the test's 0.85. The test's own comment calibrates
  that threshold over 20 runs whose worst ratio was 0.656, so 0.931 is outside the sample the
  threshold was fitted to. Five isolated repeats of the same test passed. The run that failed sits
  after roughly 1200 other tests, with the GPU in a state the isolated repeats do not reproduce, so
  the isolated passes do not settle the in-suite case.

  Do not recalibrate the threshold over more runs. The distribution being fitted is produced by the
  wrong-backward-pass defect above: the 2026-09-21 run used mlx-swift 0.31.6, which vendors mlx core 0.31.1,
  the version measured at 0 of 25 GPU gradients matching the CPU. Twelve steps on wrong gradients
  give exactly this spread. The remedy is the dependency bump the exit condition in
  `mlx-runtime-gotchas.md` describes, and this test is a concrete instance of the one condition that
  note records as still unmeasured on 0.32.x: a training loop with the cache left on. The package
  pinned core 0.32.2 from 2026-09-24 and pins core 0.32.5 from 2026-12-26. This test's distribution on
  either core is not recorded. Run it 20 or more times on the current pin and record the result before
  changing the threshold.
