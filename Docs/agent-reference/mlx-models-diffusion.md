<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: Stable Diffusion and latent diffusion

The diffusion backend seam and schedulers, the SD networks and pipelines, IP-Adapter, TAESD.

- `NFKMLXDiffusionBackend` — a bring-your-own MLX diffusion model (iterative sampler, not a single
  forward). The consumer supplies `encode` (request + bridged image/mask → `NFKDiffusionContext`),
  `denoise` (latent + timestep + context + guidance → prediction), `decode` (latent → image tensor),
  and a scheduler; the backend owns the loop, per-step progress/cancellation, and the image bridge.
  No source latent runs text-to-image; a source latent runs image-to-image (`NFKParameterStrength`);
  a source latent + mask runs inpainting (kept region held to the source each step). The backend sets
  `encodingSeed` around `encode`, and an encode that draws a latent from an autoencoder's distribution
  takes its noise from `encodingNoise`: the run's seed advanced by 1 for the source image and by 2 for the
  masked image, from the same SplitMix64 stream as the initial noise.
  Strength follows diffusers' `get_timesteps`: `int(steps · strength)` steps run, so the loop starts at
  `steps − int(steps · strength)` (strength 0.8 over 50 steps starts at 10). An inpainting run at
  strength 1 starts from noise alone, as the reference's does. The run executes inside
  `NFKMLXErrorScope`, so an MLX error (an allocation the device refuses, a shape a model cannot take)
  ends the loop and throws `NFKMLXError.runtimeFailure` instead of ending the process.
  `windowedContinuation(...)` produces output longer than the model's window, the `NFKMLXMusic3`
  mechanism lifted out for reuse: it tiles one axis into overlapping windows and keeps continuity
  Inside the sampler — each window's overlap is held to the previous window's finished latent,
  re-noised to the current step's level through `scheduler.addNoise` (the same primitive the inpaint
  path uses, so it is scheduler-agnostic rather than flow-specific), locked to it after the loop,
  and the windows stitched at the hop stride. It is a static helper over the shared-conditioning
  case (text-to-long-image, an extendable texture); a per-window `condition` encoder like the music
  path's keeps its own specialized loop. `windowStarts` pulls the final window back to end exactly
  at the total. Tested by single-window equivalence to the plain loop and that the overlap hold
  changes the result (`NFKMLXDiffusionWindowedTests`). `NFKDiffusionLatentPreview` gives the
  progress callback something to show. A full decode per step costs more than the sampling, so the
  preview is a 1×1 convolution over the channel axis — twelve weights and three biases for a
  four-channel latent — reported as the job's `partialResult`, the same mechanism a streaming text
  backend uses. `previewEverySteps` thins it. `.passthrough` suits a latent already in image space;
  `.stableDiffusion` and `.stableDiffusionXL` are the published latent-RGB factors, and what is
  measured about them is how closely they track a real decode: against the released SD 1.5
  autoencoder, on a latent encoded from a real photograph, the shipped map reproduces the decode's
  structure at a mean-removed correlation of **0.93**. Raw cosine is the wrong measure here and the
  first version of that test used it — two nearly constant grey images score 0.98, so cosine cannot
  tell a preview showing the picture from a flat rectangle of the right brightness. It also fed the
  map a latent at the autoencoder's scale rather than the sampler's; the pipeline divides by
  `scaleFactor` before the autoencoder, so the two differ by 5.5× and the earlier numbers were
  artifacts of that. `fitted(latentChannels:decode:sample:)` derives a map from any decoder by least
  squares, which is the route for a model with no published factors — though a map fitted on noise
  scores 0.917 where the shipped coefficients score 0.931, so fit on latents encoded from real
  images. A preview is a progress indicator, so a mismatched map returns nil rather than failing the
  run it is only reporting on. `NFKDiffusionScheduler` is the sampler seam. `NFKDDIMScheduler` is at
  reference parity against diffusers' own `DDIMScheduler` (worst per-step latent cosine
  0.9999999999999941, add-noise 0.9999999999999983, and the schedule it visits matches exactly).
  Reaching it corrected two things the sampler had wrong: it divided the training range evenly (999,
  949, … 49) where the reference walks a fixed stride and adds **`steps_offset`** (951, 901, … 1),
  and its final step denoised against a signal ratio of 1 where the released configurations set
  **`set_alpha_to_one: false`** and use the ratio at training step 0, which deliberately leaves a
  little noise. Both are now init parameters defaulting to the released Stable Diffusion values. The
  four `diffusion-*` reference stand-ins pass `setsAlphaToOne: true`, because an oracle that drives
  the loop to an exact target only lands on it when the last step denoises fully. `NFKDDIMScheduler`
  (epsilon/v/sample prediction types), `NFKLCMScheduler` (few-step latent-consistency: consistency
  boundary `c_out·x₀ + c_skip·latent`, then fresh step-keyed deterministic noise from the same
  SplitMix64 stream), and `NFKTCDScheduler` (trajectory consistency, diffusers' `TCDScheduler`: the
  LCM schedule, but the "previous" timestep after the last step is 0, not −1, so the final step's
  signal ratio is training step 0's; each step re-noises the clean estimate to `floor((1 − eta) ·
  next)` and, when not final, carries it to the next level with fresh noise; eta 1 is the Hyper-SD
  recipe, eta 0 deterministic; `NFKDDIMScheduler.train(withAlphaBar:)` recovers the next training
  step from the ratio the schedule recorded) ship. Noise is a deterministic SplitMix64 + Box–Muller
  stream, so a run is repeatable without the MLX random state. Reference pipelines register by name
  via `NFKMLXReferenceModels`: `registerDiffusionUpscaler` (2× upscale), `registerDiffusionDepth`
  (Marigold-style depth), `registerDiffusionInpainter`, `registerControlNet`
  (`diffusion-controlnet`: a control map under the core key `NFKInputControl` →
  `context.conditioning["control"]`, the slot a real ControlNet `denoise` reads to inject
  residuals). To stay CI-runnable without real weights, their `denoise` is an oracle epsilon that
  drives the loop to a target derived from the input; a real integration swaps the oracle for a
  trained UNet forward. ControlNet/LCM need no full SD reimplementation: LCM is a scheduler swap,
  ControlNet is a `denoise` closure over `conditioning["control"]`; the UNet is brought by the
  consumer's `denoise` or a dynamically linked SD engine.
- `NFKMLXSDUNet` / `NFKMLXSDAutoencoder` (`NFKMLXStableDiffusionModels.swift`) — the real
  `UNet2DConditionModel` and `AutoencoderKL` in `MLXNN`, in the diffusers layout. One implementation
  serves every latent-diffusion model here, sharing one structure and differing only in the scalars a
  configuration carries (channel widths, which levels attend, the cross-attention width,
  convolution-versus-linear transformer projections, a class embedding, how many transformer blocks an
  attention runs, whether a pooled embedding joins the timestep). Reference parity against diffusers on
  every released configuration: SD-1.5-inpainting UNet 0.9999999999993, Marigold UNet 0.99999999999,
  ×4-upscaler UNet 0.9999999999973, SD 2.1 UNet 0.9999999993, SDXL UNet 0.9999999999955, SD autoencoder
  0.99999999982 latent / 0.99999999917 decoded, upscaler autoencoder 0.99999999998 / 0.99999999992.
  Every one covered on the first triage run.
  SDXL adds two axes and no new structure: `transformerLayers` (`transformer_layers_per_block`,
  `[1, 2, 10]` — the coarsest level runs ten transformer blocks where every earlier release runs one)
  and `additionEmbedding` (`addition_embed_type: "text_time"` — six `time_ids`, the original size, the
  crop's top-left corner, and the target size, each embedded at 256 and run together into 1536, joined
  by the second tower's 1280-wide pooled embedding and projected to the timestep's width).
  Three details are load-bearing. `only_cross_attention` (the ×4 upscaler sets it on three levels)
  makes a block's first attention a cross-attention too, so its keys and values take the context's
  width; nothing in the checkpoint's key names says so, only the tensor shapes, and MLX adopts a
  checkpoint's shapes wholesale, so getting it wrong loads cleanly and fails later. The transformer's
  input normalization uses epsilon 1e-6 where every resnet uses 1e-5. Each up block's upsample takes
  the next skip's size (diffusers' `forward_upsample_size`), so a latent the downsampling does not
  divide (a 1000- or 520-pixel side, a catalog-valid 1008 or 528, a 1920 × 1080 source) runs at its
  own size; a size the downsampling divides takes the plain ×2. The autoencoder's downsampling
  convolution pads asymmetrically (right and bottom only), where the UNet's pads evenly. The SD 1.5
  autoencoders also predate the diffusers attention rename, so `remapVAEKey` accepts
  `query`/`key`/`value`/`proj_attn` as well as `to_q`/`to_k`/`to_v`/`to_out.0`.
  Oracle: diffusers cannot be installed beside the other oracles here (it needs a newer transformers
  than the 4.33.3 the Whisper / CLIP / SegFormer records were measured against), so it lives in its own
  virtual environment and every `sd_*` mode of `run_reference.py` runs under that interpreter. The
  manifest's `oracle_environments` records where it is and how to rebuild it. Weights are the released
  diffusers layout, one checkpoint per network.
- `NFKMLXSDPipeline` — a UNet and an autoencoder together, plus the text conditioning the released
  checkpoints cross-attend to. The tower is not on this path: the caller brings the embedding
  (`loadTextContext(from:)` reads a `[tokens, dimensions]` tensor), which is what the image-conditioned
  models here do (a model that takes no prompt still expects the embedding of an empty one).
  `NFKMLXTextToImage` is the path that owns a tower, because a prompt is its input.
  `loadWeights(unetURL:vaeURL:)` reads the released layout; `loadWeights(from:)` reads a single file
  holding both under `unet.`/`vae.`, which is what `NFKMLXWeights.save` writes, so a fine-tuned
  pipeline reloads through one path.
- `NFKMLXStableDiffusionInpaint` (`@objc`) — Stable Diffusion inpainting on `NFKMLXDiffusionBackend`,
  over those real networks. `encode` VAE-encodes the plate and the masked plate and builds the
  nine-channel conditioning (noisy latent, then mask, then masked-image latent, in that order);
  `denoise` is the UNet (epsilon); `decode` is the VAE. The backend runs the DDIM loop and the per-step
  inpaint compositing. The masked-image latent is the plate with the hole blanked and then encoded, not
  the plate's latent with the hole blanked; the encoder is not local, so the two differ. A mask of
  another size than the plate is resized to it (bilinear) and thresholded at 0.5, as the reference's
  mask processor binarizes it. Both latents are
  draws from the encoded distribution (`sampledLatent`), as diffusers' `_encode_vae_image` takes them;
  `NFKMLXTextToImage`'s image-to-image draws its source the same way. `+register`
  under `sd-inpaint`: a release directory builds through `backendWithDirectoryURL:error:`, a single
  checkpoint through `backendWithWeightsURL:error:`. The catalog downloads the release directory as
  published (`unet/`, `vae/`, `text_encoder/` as `.fp16.safetensors`, `tokenizer/`, and the two network
  configurations); the networks load at float32, and the release's CLIP text encoder stays loaded for the
  request's prompts. A request without a prompt encodes `""`, as diffusers' pipeline does, and runs one pass a
  step; a prompt that differs from the negative one runs classifier-free guidance, 7.5 by default. The directory
  factory holds LoRA adapters unmerged (`backendWithDirectoryURL:adapterURLs:strengths:error:`). Pipeline and
  offline round-trip tested under xcodebuild; no reference-parity record yet. Two departures from
  diffusers' `StableDiffusionInpaintPipeline` stood in the way of one; one remains: the backend
  composites the kept region back at every step, where the reference's nine-channel path does not. At
  strength 1 the loop starts from noise alone, as the reference's does.
  Default request (2026-12-05): at 1024² the UNet's 16,384-token self-attention has 40-wide heads, which
  MLX's fused kernel does not take, so the float32 fallback runs over blocks of query rows
  (`NFKReferenceRounding`). One step at 1024² peaks 11.39 GB above the weights.
- `NFKMLXTextToImage` (`@objc`) — Stable Diffusion **text-to-image**, on `NFKMLXDiffusionBackend`, and
  what `NFKMLXBackend` is built from. With a source image and a mask it inpaints through the plain
  four-channel UNet, as diffusers' `StableDiffusionInpaintPipeline` does for a UNet without mask
  channels: the mask is binarized at the image size, reduced to the latent grid (nearest), and the
  backend holds the black region to the source latent at every step. `encode` turns the prompt into a conditioning sequence, `denoise`
  is the UNet with classifier-free guidance, `decode` is the autoencoder; the backend owns the loop.
  Above a guidance of 1 the conditional and unconditional predictions run as one batch of two, which
  makes guidance one forward pass rather than two, ordered unconditional first as the reference reads it
  back. `NFKMLXSDTextToImageConfiguration` carries the three releases
  (`.stableDiffusion15`, `.stableDiffusion21` / `.stableDiffusion21V`, `.sdxlTurbo`), and
  `NFKMLXSDReleaseFiles(directoryURL:)` resolves a downloaded release's tree (`unet/`, `vae/`,
  `text_encoder/`, `tokenizer/`, and for SDXL `text_encoder_2/` and `tokenizer_2/`), accepting the
  `.fp16.safetensors` spelling a half-precision-only release uses.
  Reference parity end to end against diffusers' own pipelines, starting from the reference's own
  initial latent (matching a random source across two implementations proves nothing about either):
  SD 1.5 image cosine 0.999998948, SD 2.1 (v-prediction) 0.9999986, SDXL-Turbo 0.9999973, SDXL with
  guidance 0.9999990, SDXL with no negative prompt 0.9999988. The record also carries the per-step
  latents and the first guided prediction, so a whole-picture mismatch says which stage diverged.
  The sampler is DDIM in every case, including SDXL-Turbo, whose release names
  `EulerAncestralDiscreteScheduler`; both sides run DDIM at the release's own `timestep_spacing`, so
  the comparison measures this port rather than two different samplers. A caller wanting the released
  sampler exactly brings one through `NFKDiffusionScheduler`. Three details are load-bearing, and each
  one first showed up as a wrong picture. Stable Diffusion 2.x pads a prompt with `!` (id 0), not the
  end marker, and `special_tokens_map.json` overrides `tokenizer_config.json`, which is where that is
  written, so reading only the config pads with 75 end markers and the model reads a different sentence
  (that scored 0.825). A bfloat16 release turns a float32 module into a bfloat16 one, because MLX's
  `update(parameters:)` adopts a checkpoint's element type along with its values; the SD 2.1 text tower
  and autoencoder are published that way, and it cost three orders of magnitude (0.9999956 against
  0.9999999999841). `NFKMLXWeightPrecision` makes that a choice rather than an accident.
  `force_zeros_for_empty_prompt` acts on an absent negative prompt, not an empty one: the reference's
  condition is `negative_prompt is None`, and an empty string is a sentence the model is asked to encode.
  At float16 the SD 1.5 UNet with the IP-Adapter is held to diffusers at float16. Its transformer blocks
  sit at 0.3 of the accumulated floor from summation order alone. MLX's GPU matmul splits the inner
  dimension into parts summed as running float32 sums (the first transformer's `to_q` differs from torch's
  in 498 of 327,680 elements, exactly as torch's own linear summed that way does), and its layer norm sums
  its moments apart from torch's Welford update. Each transformer block is held to its order floor
  (`mlx-parity-checklist.md`). SD 2.1's UNet at float16 carries an end-to-end order floor: one reduction
  changed alone moves the reference's own end-to-end distance to as much as 4.21 times its floor. In
  PyTorch's arithmetic (`NFKMLXArithmeticReference`) every SD 1.5 transformer block sits within its order
  floor, the farthest at 0.89 of it, and SD 2.1's end-to-end distance from float32 is 1.37 of its floor,
  inside its widest rerun's 4.21.
  A custom GPU kernel that copies torch's summation order is written only if a repository Issue requests
  it.
  The float16 choice (`NFKMLXCatalogImage.float16StableDiffusionReleases`) converts each floating tensor
  as `loadUNetWeights`, `loadVAEWeights`, and `NFKMLXSDTextEncoder.loadWeights` read it
  (`castingTo:`), in groups through `NFKMLXReleaseWeights.convertedCheckpoint`. A release takes it where
  a float16 parity test on its weights holds every network the conversion reaches:
  - SD 1.5: the UNet with the IP-Adapter, the autoencoder, and the text tower. The text tower rounded to
    float16 equals SDXL-Turbo's `text_encoder/model.fp16.safetensors` in all 196 tensors, so
    `testSDXLTextTowersInFloat16MatchTheFloat16Reference` holds it.
  - SDXL-Turbo: the UNet and both text towers. The autoencoder sets `force_upcast`, so the converted
    autoencoder widens back to float32, as diffusers upcasts its float16 one, and the memory plan counts
    it at float32 (`NFKMLXLoadPlan` `castDirectories` names `unet` and the two text towers).
  - Not offered: LCM Dreamshaper v7, whose text tower is fine-tuned (all 196 tensors differ from CLIP-L)
    and whose UNet has no float16 test; SD 2.1 base, whose OpenCLIP-H tower has none; SDXL base, which
    publishes float16 and loads as published; the adapters, whose merge into a float16 UNet has none.
  `testAFloat16LoadConvertsEachNetworkAsAFloat32LoadAndACastDo` holds the converting load to the bits a
  float32 load and a cast give, which is what the parity tests measure.
  `NFKMLXStableDiffusionTraining.swift` ports the LoRA step of diffusers' `train_text_to_image_lora.py` and
  `train_dreambooth_inpaint_lora.py` at 6edb1d8 (`run_reference.py sd_lora_loss`, `sd` env,
  `IK_PARITY_SD_LORA_LOSS`, three tiny random UNets: the noise, the velocity, and the inpainting UNet's nine
  channels). The loss, plain and under `--snr_gamma 5`, is within 2e-7 of the reference, and the lowest gradient
  cosine over the 64 adapter tensors of each is 0.99999999995938. The adapter file carries the trainers' names,
  `.lora.down.weight` and `.lora.up.weight`. The inpainting trainer's `random_mask` paints with Pillow, whose
  ellipse is a walk along the outline that no closed formula gives: testing each pixel against the ellipse's
  equation moved 1.7 % of the painted pixels at 24 pixels a side and 0.25 % at 128. A side drawn as 0 or 1 can put
  the shape's center one past the last pixel, where Pillow paints nothing. The released SD 1.5 trained for 16
  steps on one 256-pixel picture takes a held-out loss from 0.00185 to 0.00105.
- `NFKMLXSDTextEncoderNet` / `NFKMLXSDTextEncoder` — the CLIP text tower the releases cross-attend to,
  built from `NFKMLXCLIP`'s own blocks (one implementation, four configurations). `NFKSDTextOutput`
  spells the difference between the releases: SD 1.x and 2.x read the last hidden state after the final
  layer normalization (2.x drops the tower's 24th layer in its own configuration rather than skipping it
  here), while SDXL reads the penultimate one, before that normalization. Only SDXL's second tower
  carries a projection, and it is the pooled embedding SDXL's UNet conditions on; the pooled path runs
  the whole stack through the final normalization even when the sequence stops a layer short, and reads
  the position of the highest token id (the reference's rule, which the padding repeats, so the first
  occurrence is the one). The releases are a `transformers` CLIPTextModel, whose attention stores
  separate `q_proj`/`k_proj`/`v_proj` where the module keeps the reference's fused projection, so the
  remap concatenates three tensors into one, which a 1:1 key map cannot express, as SegFormer's `kv` is
  a two-into-one. The activation is `quick_gelu` for SD 1.x and the exact error-function GELU for the
  OpenCLIP towers, not the tanh approximation its neighbour `gelu_new` selects. Reference parity on
  every released tower: SD 1.5 0.9999999999986,
  SD 2.1 0.9999999999841, SDXL primary 0.9999999999986, SDXL secondary 0.9999999999257 (pooled
  0.9999999999820).
- `NFKMLXSDLoRA` — released Stable Diffusion adapters, merged into `NFKMLXSDUNet` or held unmerged
  beside the UNet's and the text towers' weights: the LCM-LoRA and SDXL-Lightning distillations, and
  the style and subject fine-tunes people train. Three key layouts: kohya over diffusers module names
  (`lora_unet_<path with underscores>`, `.lora_down.weight` / `.lora_up.weight` / a scalar `.alpha`),
  kohya over the original model's block names (`lora_unet_input_blocks_<n>_<m>_…`,
  `middle_block_<m>`, `output_blocks_<n>_<m>`, which kohya writes for SDXL),
  and PEFT (`unet.<path>`, `.lora_A.weight` / `.lora_B.weight`, or the older `.lora.down/.up.weight`).
  A PEFT file's scaling is `lora_alpha / r` from diffusers' `lora_adapter_metadata` (prefix `unet.`,
  `text_encoder.`, `text_encoder_2.`) where it is recorded, else 1. The text towers' keys are
  `lora_te_` / `lora_te1_` / `lora_te2_` (kohya) and `text_encoder.` / `text_encoder_2.` (PEFT) over the
  `transformers` CLIP names. LoHa (`hada_`), LoKr (`lokr_`), and DoRA keys are refused by name. The
  underscore spelling is ambiguous against module names that also carry underscores (`to_out_0`,
  `ff_net_0_proj`, `time_emb_proj`), so the reader never splits a key: it spells every linear and
  convolution of the model each way an adapter may (`diffusersPath`, the inverse of `remapUNetKey`;
  dots to underscores; and `originalPath`, the original block name) and looks the file's targets up.
  The original names number the input blocks `1 + l·(P+1) + j` for level `l`'s layer `j` (`.0` the
  residual block, `.1` the transformer), the downsamplers `(l+1)·(P+1)` (`.0.op`), the middle block
  `.0` / `.1` / `.2`, and the output blocks `u·(P+1) + j` with the upsampler after the transformer where
  the level attends (`.2.conv`, else `.1.conv`); inside a residual block `in_layers.2` is `conv1`,
  `out_layers.3` `conv2`, `emb_layers.1` `time_emb_proj`, and `skip_connection` `conv_shortcut`;
  `time_embed.0/2`, `label_emb.0.0/2`, `input_blocks.0.0`, and `out.2` are the time and addition
  embeddings and the outer convolutions. A
  convolution target stores `lora_down` as `[rank, in, kH, kW]` and `lora_up` as `[out, rank, 1,
  1]`; the delta is `up · down` over the rank axis, reshaped to `[out, in, kH, kW]` and transposed
  to the module's `[out, kH, kW, in]`. A 1×1 kernel on a linear target (`proj_in` under
  `use_linear_projection`) reshapes to the matrix. The strength is `scale · alpha / rank`; the
  product forms in float32 and takes the weight's type, which is diffusers' `fuse_lora`. A merge
  reaches the UNet alone: a file that also carries text-tower keys is refused unless the caller passes
  `ignoringTextEncoderKeys: true`, and the report then counts the keys left alone; a UNet key that
  names no layer is refused before any weight changes. Held unmerged (`attach`, through
  `NFKMLXSDTextToImageModel.attachAdapters` and the `adapters` load option), each targeted layer becomes
  an `NFKMLXAdaptedLinear` / `NFKMLXAdaptedConv2d` that keeps the replaced layer (so `NFKLinear`'s and
  `NFKConv2d`'s half-precision rounding stays) and adds `strength · scaling · up(down(x))` per adapter,
  as PEFT's unmerged layer does; a convolution's down kernel runs at the base convolution's stride and
  padding. CLIP's fused `in_proj_weight` takes the query, key, and value adapters as three part detours
  (`NFKCLIPAttention.projectionDetours`). The detours hold their arrays at the weight's type. A run's
  strengths ride a task-local (`NFKMLXAdapterRun.strengths`) set from `NFKParameterAdapterStrengths` in
  the encode and every denoising step, so two runs in flight read their own; strength 0 skips the
  detour. An adapter for a tower the release lacks, or for a layer it lacks, is refused before any layer
  changes. Held adapters are measured stacked against diffusers' `load_lora_weights` + `set_adapters`
  over 4 steps at 32×32 latents (`IK_PARITY_SD15_ADAPTERS_T2I`, `IK_PARITY_SDXL_ADAPTERS_T2I`). SD 1.5,
  the Monet adapter (UNet and text tower) at 0.8 with the LCM-LoRA at 0.6 over 542 layers: first
  prediction cosine 0.99999999991, image 0.99999889 against the reference picture's own 8-bit floor of
  0.99999889. SDXL, Detail Tweaker XL (both text towers and the UNet) at −0.5 with the IKEA adapter
  (UNet, resnet convolutions included) at 0.7 over 1774 layers: first prediction 0.99999999989, image
  0.99999926 against a floor of 0.99999927. The same records at strength 0 give first-prediction
  cosines of 0.74 and 0.80, so the comparison reads the adapters. The LCM-LoRA for SD 1.5 adapts 278 targets
  (attention, feed-forward, projections, resnet convolutions, time projections), the SDXL adapters
  788. `NFKMLXSDSampler` / `withSampler` give an adapter the sampler it was distilled for: `.lcm`
  runs `NFKLCMScheduler` at 4 steps, guidance 1; `.ddimTrailing` counts DDIM down from the end of
  the training range at 4 steps, no guidance (SDXL-Lightning, SDXL-Turbo). A configuration already
  on the requested sampler keeps its own steps and guidance, so `.latentConsistency15` keeps
  guidance 8 through the Objective-C factory. The backend seeds the sampler from the request
  (`NFKDiffusionScheduler.seeded`), so `NFKParameterSeed` changes the LCM re-noising draws along
  with the initial latent. Hyper-SD's SD adapters (ByteDance/Hyper-SD, UNet-only kohya files, rank
  64, no text-tower keys; the SD 1.5 files adapt 278 targets, the SDXL files 788, downsampler
  convolutions included) merge through the same reader: the N-step files run `.ddimTrailing` at
  guidance 0, the CFG-preserved 8- and 12-step files `.ddimTrailing` at 8 or 12 steps with guidance
  5 to 8, and the unified `1step` files `.tcd` (`NFKTCDScheduler`, eta 1, one to eight steps;
  `NFKMLXTextToImageParameterKey.trajectoryConsistencyEta` sets eta per request, through the
  backend's `schedulerForRequest` seam). Their SD half is under the CreativeML Open RAIL++-M License
  (LICENSE.md, "other SD-related models", Copyright (c) 2024 Bytedance Inc.); the FLUX half carries
  FLUX.1 [dev] non-commercial terms and the SD3 half the Stability Community license, and neither is
  taken. Catalog names `hyper-sd15-4steps-lora`, `hyper-sdxl-4steps-lora`,
  `hyper-sd15-8steps-cfg-lora`, `hyper-sdxl-8steps-cfg-lora`, `hyper-sd15-1step-lora`,
  `hyper-sdxl-1step-lora` (`NFKMLXCatalogImage.hyperSDAdapters`; `StableDiffusionAdapter` carries
  the trained steps and guidance where they differ from the sampler's defaults). Parity, with the
  adapter fused in diffusers (records `IK_PARITY_HYPER_{SD15,SDXL}_{4STEP,8STEP_CFG,UNIFIED}_T2I`,
  the unified records at 2 steps so the re-noising step and the final-step rule both run): SD 1.5
  4-step image cosine 0.99999862 (mean abs 0.00073), SDXL 4-step 0.99999953 (0.00035), SD 1.5 8-step
  CFG 0.99999558 (0.00117), SDXL 8-step CFG 0.99999947 (0.00038), SD 1.5 unified 0.99999725
  (0.00097), SDXL unified 0.99999938 (0.00053); every context ≥ 0.9999999999969, every first
  prediction ≥ 0.9999999999934, every per-step latent ≥ 0.9999896575. Five of the six image figures
  sit within 1e-9 of their picture's own 8-bit floor; the SD 1.5 8-step CFG figure sits 3e-6 below
  its floor (0.99999859) because its eight guided steps compound a 1e-12 step-0 difference to 1e-5
  by step 7, and that compounding is the trajectory's own: two reference runs differing by a 1e-6
  unit-noise jitter on the initial latent (`IK_SD_LATENT_JITTER`) end ×3478 apart in relative
  distance (3.5e-3; picture 1 − cos 1.8e-6), ×2.8 after step 0, ×21 at step 2, ×144 at step 3, where
  the SDXL 8-step CFG run at the same recipe grows ×60 (picture 1 − cos 6.7e-9). Teacher-forced,
  each step's prediction from the reference's own latent after step k − 1 matches the reference's at
  every branch ≥ 0.9999999999972 and every guided prediction ≥ 0.9999999998993 at all eight steps
  (the SDXL run: ≥ 0.9999999999977 and ≥ 0.9999999999250), so no single step, branch, decode, or
  merge carries the gap; the SD 1.5 UNet at 256 px under guidance 5 amplifies float32 noise the same
  way on both sides. The records carry `branches` [steps, 1 or 2, side, side, C] (a UNet forward
  hook) and `guided_predictions` (a `scheduler.step` wrapper), the helper prints the teacher-forced
  lines when they are present, and `IK_DIAG_<key without IK_>` in the test process's environment
  names a record ahead of `~/.inferkit-validation.json` for that process (the JSON otherwise wins
  over the environment). The first SD 1.5 trailing records sampled leading with offset (751, 501,
  251, 1) because diffusers' `from_config` drops an overridden `timestep_spacing` the stored SD 1.5
  config lists in `_use_default_values`; the oracle strips the key, and the records were re-made.
  Parity, with the adapter fused in diffusers through `load_lora_weights` + `fuse_lora` (the
  diffusers venv carries `peft` for it), from the reference's own initial latent: LCM-LoRA on SD 1.5
  (`IK_PARITY_SD15_LCM_LORA_T2I`) image cosine 0.99999858, mean abs 0.00089; context
  0.9999999999984, first prediction 0.9999999999997, per-step latents ≥ 0.99999999596.
  SDXL-Lightning four-step on SDXL base (`IK_PARITY_SDXL_LIGHTNING_T2I`, DDIM trailing both sides
  through `IK_SD_SPACING`) image cosine 0.99999917, mean abs 0.00056; context 0.9999999999969, first
  prediction 0.9999999999995, per-step latents ≥ 0.9999999998. Two reference facts carry the LCM
  path: `LCMScheduler` spaces its schedule over `original_inference_steps` (50) as `floor(i · 50 /
  n)` into `19, 39, …, 999` reversed (4 steps: 999, 759, 499, 259), each step's previous ratio is
  the next step's, and the last step returns `denoised` without re-noising whatever
  `set_alpha_to_one` says; and the sampler re-noises every other step with a fresh draw, so the
  record carries the draws (`noises`, a `randn_tensor` hook in the oracle) and the port takes them
  through `NFKLCMScheduler.noise`.
- `NFKMLXAdapterMerging` — writes a release folder with adapters merged in. It works on the released tensors under
  their own names and never builds a network, so the output is in diffusers' layout and diffusers reads it. The
  adapters parse through `NFKMLXSDLoRA.ParsedAdapter`; the spellings come from the file's tensor names, and the
  original block names from the level counts in `unet/config.json`. The text encoders merge too, because the released
  files hold `q_proj`, `k_proj`, and `v_proj` apart. Several deltas on one weight sum in float32 and round once,
  where merging one after another in memory rounds each time. The output leaves out weights the merge does not reach
  (a top-level `.ckpt`, a merged component's `.fp16` or `.bin` variant), which would hold the unmerged model. Links are
  followed, since a download cache's snapshot is made of them. It writes beside the output and moves the folder into
  place last.
- `NFKMLXSDTextToImageConfiguration.latentConsistency15` — LCM Dreamshaper v7, a whole latent
  consistency model (release `.lcmDreamshaperV7`), drawing 768 pixels by default (the release UNet's
  `sample_size` 96): SD 1.5 geometry plus `time_cond_proj_dim` 256
  (`NFKMLXSDUNetConfiguration.timeConditionProjectionDimensions`, `time_embedding.cond_proj`, a
  `Linear(256, 320, bias: false)` added to the time embedding's input;
  `NFKMLXSDUNet.guidanceEmbedding(scale:channels:)` forms the input). The pipeline's
  `get_guidance_scale_embedding` embeds `(guidance − 1) · 1000` sines first over frequencies `i · step`
  with `step = −log(10000) / (half − 1)`, formed in that order (the timestep embedding divides by `half`
  and puts cosines first), and a UNet that carries the projection runs no classifier-free guidance
  whatever the scale (`do_classifier_free_guidance` requires `time_cond_proj_dim is None`), so `denoise`
  runs one pass with the embedding. The release ships float32 only (`SimianLuo/LCM_Dreamshaper_v7`, MIT).
  Parity (`IK_PARITY_LCM_DREAMSHAPER_T2I`, 4 steps, guidance 8) image cosine 0.99999278, mean abs
  0.00098; context 0.9999999999986, first prediction 0.9999999999998, per-step latents ≥ 0.99999999978.
  The image figure sits below the other SD end-to-end figures because the test reads the public path's
  picture back through `CGImage`, which rounds to eight bits; the reference picture rounded to eight bits
  against itself measures cosine 0.9999927803, mean abs 0.00098, the end-to-end figures exactly. This
  picture is dark (RMS 0.297, no saturated pixel), so the same
  rounding noise is a larger share of its signal than of the brighter, partly saturated SD 1.5, SD 2.1,
  LCM-LoRA, and Lightning pictures (their own floors: 0.99999894, 0.99999862, 0.99999858, 0.99999917).
  The uniform-rounding model predicts the floor from the picture alone: `1 − cos ≈ (1/255)² / (24 ·
  mean(x²))`. `verifyTextToImage` prints each record's floor, the image cosine against the eight-bit
  reference, and the decode seam in float (the reference's final latent and the run's own final latent
  through `NFKMLXSDAutoencoder`, against the reference picture before rounding). For LCM Dreamshaper the
  reference's final latent decodes to the reference picture at 0.999999999997 (mean abs 3.2e-7), the
  run's own final latent at 0.99999999968 (mean abs 2.3e-6), and the public path's picture matches the
  8-bit reference at 0.99999995. The other four records measure the same way: each image figure sits
  within 6e-8 of its own floor, and the reference final latent of each record that carries one
  (LCM-LoRA, SD 2.1, Lightning; the SD 1.5 record has no per-step trace) decodes at ≥ 0.99999999999.
  Customization: offline. The model is a consistency distillation of SD 1.5, and its objective needs
  the teacher UNet and the ODE solver of the distillation; the SD 1.5 LoRA recipe does not describe it.
  SDXL base 1.0 (`.sdxl`, release `.sdxlBase`) joins as the base the Lightning adapters merge into;
  the Turbo directory does not stand in for it. Its download takes the half-precision files
  and the two network `config.json`s, which `upcast_attention` and `force_upcast` are read from; a VAE
  config without `force_upcast` upcasts, the reference's default.
- `NFKMLXSDPromptTokenizer` — the release's `tokenizer/` directory driving the core's `NFKTokenizer`
  CLIP variant, plus the padding to the tower's context length. Token-for-token agreement with
  `transformers`' CLIPTokenizer over five prompts, including punctuation, an empty prompt, a multi-byte
  one, and the markers written out literally.
- `NFKMLXMarigold` / `NFKMLXSDUpscaler` (`@objc`) — two image-conditioned latent-diffusion models on
  `NFKMLXDiffusionBackend`, over the same real networks. Marigold (`marigold-depth`, image → depth) is
  Stable Diffusion 2 geometry and denoises a depth latent concatenated after the image latent; the ×4
  upscaler (`sd-x4-upscaler`, image → ×4 image) denoises a high-resolution latent conditioned on the
  low-resolution image itself, with a **noise level** joining the timestep through a class embedding
  (`noiseLevel`, the release's own default 20). The upscaler's autoencoder is one level shallower than
  the others, which is where its ×4 comes from. Narrowing a test configuration must keep the level
  count or the model silently becomes a ×2. Output size and round-trip tested.
  Both releases predict velocity (`prediction_type: v_prediction`), and both samplers read it.
  Marigold follows diffusers' `MarigoldDepthPipeline` (0.31):
  - the image's longer side is resized to 768 (`default_processing_resolution`; bilinear with
    antialiasing, `NFKMLXLatentModel.antialiasedBilinear`), then padded on the bottom and right with
    its edge to a multiple of 8;
  - the image latent is the encoded mean (`retrieve_latents` in `argmax` mode);
  - the UNet cross-attends to the empty prompt, `[BOS, EOS]` unpadded through the release's text
    encoder, which `backendWithDirectoryURL:error:` encodes once and releases;
  - the prediction decodes to the mean over the three channels, clipped to [−1, 1], mapped to [0, 1],
    unpadded, and resized back to the input (bilinear).
  The single-checkpoint factory has no text encoder and cross-attends to zeros. The upscaler follows
  `StableDiffusionUpscalePipeline`: its schedule is scaled-linear over betas 0.0001 to 0.02 (the
  release's `scheduler_config.json` and `low_res_scheduler` share it), the low-resolution image is
  noised to `noiseLevel` before it conditions the UNet (encoding stream 1), and from a release
  directory the text encoder conditions on `NFKInputPrompt` with classifier-free guidance at 9 against
  `NFKInputNegativePrompt` (empty by default). The release pipeline runs 75 steps, the default here.
  The reference batches the two guidance passes; this port runs them in turn and combines them through
  `NFKReferenceRounding.guided`. The parity records cover the UNet forward only, so these sampling
  facts carry no end-to-end figure.
  The catalog downloads each release as a directory (`NFKMLXCatalogImage.stableDiffusionRelease`): the
  three components' configs and full-precision safetensors and the tokenizer's `vocab.json` and
  `merges.txt`, no pickle file. The hub locator hands the snapshot directory to the registered factory,
  which routes a directory to `backendWithDirectoryURL:` (Marigold) or `backendWithDirectoryURL:noiseLevel:`
  (the upscaler, at the release's 20), so a catalog load reads the release's text encoder and tokenizer.
  Marigold's download is 5.16 GB, the upscaler's 3.48 GB.
  The upscaler's folder factory `backendWithDirectoryURL:noiseLevel:residency:textEncoderPrecision:error:`
  (the registry reads `NFKModelLoadOptionResidency` and `NFKModelLoadOptionPrecision`) plans two stages,
  the text encoder, and the UNet with the autoencoder:
  - `resident` keeps the float32 text encoder (1.36 GB) loaded between requests;
  - `staged` loads it for each request, encodes both prompts, and releases it before the UNet runs; the
    UNet and the autoencoder stay loaded;
  - `automatic`, the default, is resident where both stages fit beside a catalog load's request memory.
  The catalog's estimate at its request size: resident 18.8 GB peak, staged 17.4 GB, so a 32 GB Mac
  stages. `NFKModelPrecisionBFloat16` converts the text encoder alone as it is read (0.68 GB) and its
  features feed the float32 UNet; float16 is refused. The bfloat16 tower is held to transformers'
  `CLIPTextModel` at bfloat16 (`clip_text_probe`, `IK_VAL_SD_X4_UPSCALER_TEXT`, records
  `sd_x4_upscaler_clip_h_bf16` / `_f32`): every layer within its block floor (24 of 24 seams, median
  0.0128, worst layer 20 at 0.0813); the pooled state 3.522e-05 from float32, against the reference's own
  3.589e-05.
  Marigold encodes its empty prompt once at load and releases the encoder, so it takes neither option.
  Customization: `NFKMLXMarigold.fineTune` and `NFKMLXSDUpscaler.fineTune` (`NFKMLXMarigoldTraining.swift`,
  `NFKMLXSDUpscalerTraining.swift`, over `NFKMLXLatentDiffusionTraining.swift`) train LoRA adapters on the UNet or, with
  `.everything`, all of it, which is what both authors train. Neither publishes adapter training; the adapters are diffusers'
  for Stable Diffusion (rank 4 on the attention projections, 1e-4).
  - Marigold is held to prs-eth/Marigold at 2bfbdea (`src/trainer/marigold_depth_trainer.py`): the mean squared error on the
    velocity over the latent cells whose 64 pixels are all known, multi-resolution noise at strength 0.9 annealed by the
    timestep, torch's Adam at 3e-5 under `IterExponential`, 32 pictures an update, and no clipping. A depth map's 2nd and
    98th percentiles map to [−1, 1], and zero is unknown. The trainer's own noise schedule ends without signal
    (`rescale_betas_zero_snr`), while v1.0 samples on one that does not; `NFKMLXMarigoldObjective.release(directoryURL:)`
    trains on the schedule the release samples on. The trainer reads 640×480 pictures; the reader resizes as inference does,
    to a longer side of 640.
  - The upscaler is held to `LatentUpscaleDiffusion` in Stability-AI/stablediffusion at cf1d67a
    (`ldm/models/diffusion/ddpm.py`, `configs/stable-diffusion/x4-upscaling.yaml`): the mean squared error on the velocity, the
    small picture noised at a level drawn from [0, 350) and passed as the class, torch's AdamW at 1e-4, and a constant rate.
    The published code does not describe where its small pictures come from. The reader's bicubic reduction is this port's
    default, and a caller's own small picture replaces it.
  - The oracles are `run_reference.py marigold_loss` and `sd_upscaler_loss` (`IK_PARITY_MARIGOLD_LOSS`,
    `IK_PARITY_SD_UPSCALER_LOSS`), over tiny UNets. The upscaler's runs diffusers' UNet behind the reference's own class.
  - Marigold's sampler reads `scheduler/scheduler_config.json` (`NFKMLXMarigoldModel.Schedule`): the terminal rescaling, the
    spacing, and the step offset. A release that predicts anything but the velocity is refused.
  Default request (2026-12-05): the upscaler's UNet runs at the input image's own size, so a 1024² input
  holds 1024² maps of up to 768 channels. Its forward sets `NFKMLXOrderedBlocks.stripsLargeMaps`:
  - each Winograd convolution runs over row strips, each evaluated before the next;
  - a resnet's group statistics evaluate over the whole map, and the normalization and SiLU run inside
    each strip;
  - the feed-forward runs over ordered token pieces.
  Every piece is bit-identical to the whole (`NFKMLXOrderedBlocksTests`). A decode past a 512² latent runs
  as diffusers' tiled decode with the release's 256-pixel tiles; an untiled float32 decode of a 4096²
  image holds single maps of 9 to 17 GB. One step at a 1024² input peaks 15.32 GB above the weights.
- `NFKMLXStableNormal` (`@objc`) — StableNormal-turbo (Stable-X, Apache-2.0), a one-step surface-normal
  estimator: `Stable-X/yoso-normal-v1-8-1` at `4dd7d000`, run as hugoycj/StableNormal at `1b7203c` runs it
  (`hubconf.Predictor` with `data_type="object"` over `YOSONormalsPipeline`, diffusers 0.31.0). Hi3DGen's normal
  stage. `+register` under `stablenormal-turbo`; the factories `backendWithDirectoryURL:error:` and the download
  `backendWithRepo:revision:cacheDirectoryURL:error:` with its `completionHandler:` peer (the three networks, about
  2.6 GB at float16). Input `NFKInputImage`; the normal map under `NFKOutputImage` at the input's size, each
  component of the unit normal as `((clip(n, −1, 1) + 1) / 2 · 255)` truncated. The sources:
  `NFKMLXStableNormal.swift` and the shared networks in `NFKMLXStableDiffusionModels.swift`.
  - Networks (`NFKMLXStableNormalNet`): the UNet is Marigold's geometry over the four-channel image latent
    (`NFKMLXSDUNetConfiguration.yoso`); the autoencoder reads its `vae/config.json`. The ControlNet-VAE
    (`NFKMLXSDControlNetVAE`, the release's `controlnet/controlnetvae.py`) is the UNet's encoder half on the
    latent: time embedding, input convolution, down path, mid block. Its residuals are the raw skips and the
    mid block's output; the checkpoint's conditioning embedding and zero convolutions are unread, and the loader
    drops their keys. The UNet adds the residuals to its skips and mid block (`NFKSDControlResiduals`,
    `controlResiduals:`); zero residuals leave it unchanged.
  - The step is deterministic: the autoencoder's mean latent times 0.18215, the ControlNet-VAE's residuals
    over it at timestep 0, one UNet forward at timestep 0 on the same latent with those residuals and an
    all-zero text embedding (1 × 257 × 1024), and the decode renormalized per pixel. The pipeline's own
    resizes are identities, since the predictor lands the longer side on 768.
  - The predictor's byte stages, each to the integer: an RGBA image composites on white
    (`NFKMLXImageBridge.compositedOnWhite`) and its alpha above 128, resized with Pillow's `NEAREST`, is the
    object mask; `resize_image` scales the longer side to 768 and rounds each side to a multiple of 64 with
    NumPy's half-to-even rounding; the processor maps each byte to b / 255 · 2 − 1; outside the mask every
    channel reads 1; the 8-bit map resizes back with Pillow's Lanczos. Pillow's `NEAREST` starts each axis half a
    step in and advances by the scale in double precision, which at 1024 → 768 picks a different pixel from
    (x + 0.5) · scale at 99 of 768 positions. An opaque image masks nothing.
  - Oracle: `run_reference.py hi3dgen` records the normal stage's seams from the release's code on the CPU at
    float32 (the fp16 variant loaded at float32), and `hi3dgen_floor_normal` reruns the step in float64 on those
    inputs (the autoencoder, ControlNet-VAE, and UNet widened; timestep 0's sinusoid is exact in float32), both in
    the `hi3dgen` environment. The floor record holds each seam's float64 result as its float32 rounding plus the
    float32 residual, teacher-forced under the record's names and chained under `normal.chained.*`.
  - Parity (`NFKMLXStableNormalTests`, hi3dgen-run1 and hi3dgen-floor1, 2026-11-20): the composite, the mask, and
    the pixels byte for byte. Each seam is held to twice the reference's own float32-against-float64 floor. The
    latent stands at 0.0007 of its floor: the reference's float32 encoder sits 1.41e-8 (one minus the cosine)
    from float64 and the port 9.89e-12, so against the float32 record the latent reads 0.99999998598. Fed the
    record's inputs, every residual, the mid block, the UNet output (1.13), and the decode (1.28) stand within 1.44
    of their floors. Chained from the pixels, every seam stands within 0.0079 of its floor; against the float32
    record the UNet output reads 0.99999999721 and the decode 0.99999999986. The renormalization of the recorded
    decode reads 0.99999999999996. The 768² map differs in 692 of 1,769,472 bytes and the 1024² image in 1,376 of
    3,145,728, each by one level.
  - Limits: the step runs only at 768. An RGB image with no alpha takes the predictor's no-mask path.
  - **Customization: untrainable here.** hugoycj/StableNormal at `1b7203c` publishes inference scripts only
    (`scripts/inference_{indoor,object,outdoor}.py`) and no YOSO training code, so no objective exists to
    measure against. `NFKMLXStableNormalNet` stays a public network builder.
  - Runtime: one stage, resident (5.25 GB at float32). The release is published at float16 for CUDA;
    float16 and bfloat16 are not offered until a measured floor holds them. No weight quantization, streaming, or
    paging is offered.
- `NFKMLXIPAdapterImageProjection` / `NFKMLXIPAdapterAttention` — IP-Adapter, lightweight image
  conditioning for a diffusion model (steer a Stable Diffusion generation with a reference image, not
  only text). Two pieces: the image projection maps a CLIP image embedding to a short sequence of
  image-text tokens (`image_embeds` Linear → reshape → LayerNorm), and the decoupled cross-attention
  adds a second, image-conditioned attention beside the text cross-attention — `text_attn + scale·ip_attn`,
  sharing the query, through its own `to_k_ip` / `to_v_ip` projections (the reference stores those under a
  `processor.` prefix, stripped on load). The projection and the extra key/value weights are the only
  trained parameters; the base UNet is frozen, so an adapter is a small file over a shipped SD model.
  Reference parity against diffusers (`run_reference.py ip_adapter`, `ltx` env): the ImageProjection
  against `diffusers.models.embeddings.ImageProjection`, and the decoupled attention against
  `IPAdapterAttnProcessor2_0` — both cosine 0.9999999999999997. The adapter is wired into the shipped
  `NFKMLXSDUNet`: an optional `NFKSDImageConditioning` (tokens + scale, nil by default so the base UNet is
  byte-identical) threads down → mid → up → transformer block → `attn2` Only, and `NFKSDAttention` gains
  optional `to_k_ip`/`to_v_ip` attached through `update(modules:)` (assigning a `@ModuleInfo` optional
  after init does not register it). `NFKMLXIPAdapter.load(from:into:)` reads the released
  `ip-adapter_sd15.safetensors`; the adapter's sorted indices map onto the cross-attentions in
  down → up → mid order, because `UNet2DConditionModel` registers `mid_block` last. Validated in the real
  SD 1.5 UNet with the real adapter against diffusers (`run_reference.py ip_adapter_unet`,
  `IK_PARITY_IP_ADAPTER_UNET`): cosine 0.99999999999989, with the base UNet and SD 1.5 text-to-image still
  at parity. `NFKMLXTextToImage.imageAdapterBackend(configuration:directoryURL:adapterURL:scale:)` is the
  consumer path (a precomputed CLIP-ViT-H image embedding under `NFKMLXInputImageEmbedding`; under CFG the
  unconditional row takes zero image tokens, the reference's `negative_image_embeds`).
  `NFKMLXIPAdapter.fineTune` trains the projection and the `to_k_ip` / `to_v_ip` pairs at the objective of
  tencent-ailab/IP-Adapter 62e4af9's `tutorial_train.py` (`run_reference.py ip_adapter_loss`, `sd` env,
  `IK_IP_ADAPTER_SRC`, `IK_PARITY_IP_ADAPTER_LOSS`): the noise's squared error, one uniform draw per example over the
  three drop rates, zeros for a reference left out and the empty caption's states for a caption left out, AdamW 1e-4
  with decay 0.01, no clipping. The pairs start from the UNet's own `to_k` and `to_v`. The published numbering counts
  the self-attention before each cross-attention, so the file's indices are `2n + 1`.
- `NFKMLXTAESD` (`@objc`) — TAESD (Tiny AutoEncoder for Stable Diffusion), the fast preview decoder a
  latent-diffusion pipeline uses: a small distilled autoencoder mapping an image to a four-channel latent
  and back (8× down/up). The encoder and decoder are flat `nn.Sequential` stacks of 3×3 convolutions and
  residual blocks; modeling them as `[Module]` arrays makes the numeric Sequential keys (`0.weight`,
  `1.conv.0.weight`, …) match with no remap — the case the MLX-runtime note calls out as the legitimate
  use of numeric keys. `NFKTAESDBlock` is three convs (ReLU between) added back to the input then a fusing
  ReLU (skip identity, all 64→64); the downsample convs are stride-2 bias-free; the decoder clamps its
  input `tanh(x/3)·3`, upsamples nearest ×2, and ends in a `conv→3`. Parameter-free ops (ReLU, the clamp,
  the upsample) are empty marker `Module`s occupying their Sequential index; the net's forward dispatches
  by type. `NFKMLXTAESDBackend` reads `NFKInputImage` → the reconstruction under `NFKOutputImage`;
  `encode`/`decode` are the object accessors (the preview-decode use). `+register` under `taesd`. The
  release is two `.pth` files (encoder + decoder, GitHub, ~5 MB each); `Tools/taesd-to-safetensors`
  combines them into `encoder.*`/`decoder.*` keys and the loader transposes the 4-D convs. Reference
  parity against madebyollin's own `taesd.py` on the first numeric run: latent cosine 0.9999999999996,
  decode cosine 0.9999999999998, mean |difference| 1.9e-7.
  Customization: untrainable here. madebyollin/taesd at 401ce45 publishes the network and its weights
  only, with no training script, loss, or discriminator.
