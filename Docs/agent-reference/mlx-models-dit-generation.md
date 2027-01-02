<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: DiT image and video generation

LTX-Video, Z-Image, SANA, Wan, SD3, FLUX, their samplers, text encoders, and ControlNets.

At bf16 the FLUX, FLUX.2, Qwen-Image and Wan transformers place their roundings as diffusers does,
held on the tiny configurations of their float32 parity tests (`IK_DIT_DTYPE=bfloat16`, the method in
`mlx-parity-checklist.md`). FLUX and FLUX.2 are bit-exact; Qwen-Image reads 0.10 of the reference's
own bf16-versus-float32 distance, and Wan 0.24, all of it from the last float32 bit of MLX's
`exp`/`sin`/`cos` in the timestep sinusoid. Three things had been wrong. FLUX's rotary tables and every
sinusoidal timestep projection were float32 arrays that promoted the transformer's activations to
float32 against its bf16 weights; diffusers rotates in float32 and rounds once, casts the timestep and
guidance to the latents' type before the factor of 1000, and casts each projection to its embedder's
type. The attention is torch's default CPU kernel at bf16, its flash kernel (`flashAttention`), not
MLX's fused one. And the tanh GELU and SiLU round once. Wan's diffusers block also keeps its
modulation, its norms and its gated residual sums in float32, rounding each step once, and its query
and key norms are torch's `nn.RMSNorm`, which rounds once. A fourth reading, Qwen-Image at 41 times
the floor, came from the oracle: `model.to(bfloat16)` had rounded the timestep frequencies, a
non-persistent buffer that `from_pretrained` leaves float32. In the reference arithmetic the sinusoid's
exponential is torch's (`NFKReferenceRounding.exponential`), and Qwen-Image forms its exponent as diffusers
does, `(−log P · i) / half`, in either arithmetic.

The pipelines run their latents and conditioning in the transformer's type, as diffusers does
(`NFKReferenceRounding.parameterType(of:)`). FLUX, FLUX.2 and Qwen-Image draw their latents in that
type, pass the timestep as diffusers does (the schedule's value in that type, divided by 1000 there),
and take each Euler step with the velocity scaled and rounded, the sum formed in float32 and rounded
back (`eulerStep`). Wan keeps its latents float32 and casts only the transformer's input and the
prompt embeddings, as its reference pipeline does; its UniPC and DPM-Solver steps scale the velocity
in float32 and round once. Before this, a bf16 transformer received float32 latents, and its first
projection promoted every activation to float32 against bf16 weights. A float32 load takes the same
arithmetic as before.

- `NFKMLXLTXVideoVAE` (`@objc`) — the LTX-Video VAE (`AutoencoderKLLTXVideo`), the toolkit's first piece of
  video generation (the DiT and a T5 text encoder are the remaining stages) and its first 3D model. A
  **causal 3D autoencoder**: a video compresses to a spatiotemporal latent and back. The encoder is causal
  in time — each temporal convolution left-pads by repeating the first frame `kernel-1` times, so a frame
  depends only on the past (`NFKLTXCausalConv3d`, a wrapper over MLX's `Conv3d` keeping the reference's
  `.conv` key); the decoder is non-causal (symmetric pad). Downsampling is a stride-2 causal conv;
  upsampling is a conv that widens the channels ×8 then a 3D pixel shuffle (`NFKLTXUpsampler`:
  interleave the extra channels into the frame/height/width axes, drop the first frame). Resnet blocks
  normalize with a parameter-free channel RMS norm (so norm1/norm2/norm_out carry no weights; only the
  shortcut's `norm3` LayerNorm does). Encoder: **patchify** (fold each `patchT×patch×patch` block into the
  channel axis, the reference's `channel, temporal, width, height` order) → conv_in → down blocks → mid →
  RMSNorm+SiLU → conv_out (latent+1 channels; the extra channel is the posterior's shared log-variance,
  dropped for the deterministic latent). Decoder mirrors it and unpatchifies. The whole thing works in
  NDHWC (`[B, T, H, W, C]`) where the reference is NCTHW, so every patchify/pixel-shuffle reshape is the
  reference's permute re-derived for channels-last; the 5-D Conv3d weights transpose `[out,in,kT,kH,kW]` →
  `[out,kT,kH,kW,in]` at load, and the causal-conv `.conv` naming makes the keys match with no remap.
  `NFKMLXLTXVideoVAE.encode`/`decode` (Swift, over `MLXArray`) and `vae(configuration:weightsURL:)` are the
  surface; the released diffusers safetensors loads directly (converter `Tools/ltx-vae-to-safetensors` is a
  passthrough). Reference parity against diffusers' `AutoencoderKLLTXVideo` on the first numeric run
  (`run_reference.py ltx_vae`, the `ltx` oracle env — diffusers ≥ 0.32, its own venv): every encoder seam
  exact (conv_in / first down block / mid ≥ 0.99999999999), latent cosine 0.99999999999, decode cosine
  0.99999999996. A weight-free test also asserts the encoder's temporal causality (two clips sharing their
  first frames but not the last produce the same first latent frame).
  Customization: untrainable here. Lightricks/LTX-Video at 4b2d053 publishes no autoencoder training
  code: its only gradient through the autoencoder is a smoke test that backpropagates an MSE on random
  input in evaluation mode, and Lightricks/LTX-Video-Trainer freezes the autoencoder.
- `NFKMLXLTXTransformer` (`@objc`) — the LTX-Video DiT (`LTXVideoTransformer3DModel`), the denoising
  transformer of the video-generation pipeline (the stage after the VAE). A 2B sequence transformer over
  the VAE's flattened latent tokens: `proj_in` (128→2048), 28 `NFKLTXBlock`s, `norm_out`+adaLN, `proj_out`
  (2048→128). Each block is adaptive-layer-norm self-attention with 3D rotary + cross-attention to the
  text embedding + a gelu-approximate feed-forward, the six modulation parameters coming from the
  timestep through the block's own `scale_shift_table` (PixArt-α style). Attention (`NFKLTXAttention`)
  applies an across-heads RMS norm to the query and key (over the full 2048 width, before the head split),
  the 3D rotary to both (self-attention only), then SDPA; cross-attention reads the projected text and does
  not rotate. The **3D rotary** (`NFKLTXRotary`) is computed over the (frame, height, width) latent grid: a
  per-axis log-spaced frequency ramp times the scaled coordinate, cos/sin repeat-interleaved by 2, the
  leading `dim % 6` channels left unrotated. Timestep conditioning is `AdaLayerNormSingle` (a 256-wide
  sinusoidal embedding through an MLP, then SiLU + linear to `6·inner`); the text is a PixArt caption
  projection (4096→2048). The feed-forward's `net` is a `[Module]` array (`net.0.proj`, an activation
  marker, `net.2`) so the diffusers Sequential keys match. The module keys mirror the reference exactly
  (all 715 tensors), so the sharded release loads through `NFKMLXReleaseWeights.arrays` with a pass-through
  remap and no transpose (every weight ≤ 2-D). For parity the text embedding is supplied directly (the
  caption projection is inside the DiT), so the transformer is validated in isolation like the SD UNet — no
  T5 needed. Reference parity against diffusers on the first numeric run (`run_reference.py
  ltx_transformer`, the `ltx` oracle env, recorded random latent/text/timestep): every seam exact (rope
  cos/sin ≥ 0.9999999, proj_in and first block ≥ 0.99999999999) and the full 28-layer velocity cosine
  0.99999999999. The 2B weights are ~7.7 GB sharded.

  **Customization** (`NFKMLXLTXVideoTraining.swift`), against Lightricks/LTX-Video-Trainer at e055182, whose
  `LtxvModelVersion.LTXV_2B_090` loads this release and whose `ltxv_2b_lora.yaml` is the reference recipe. The
  trainer's model is diffusers' `LTXVideoTransformer3DModel` (its `uv.lock` pins diffusers 0.33.1; that file's
  forward differs from 0.41's only in the attention dispatch and the LoRA-scale decorator).
  - Targets (`NFKMLXLTXVideoTrainable`): LoRA rank 32, alpha 32, dropout 0 on `to_k`, `to_q`, `to_v`, `to_out.0`,
    which in this model are both attentions of every block (224 layers, 29.4M parameters).
  - Objective (`NFKMLXLTXVideoObjective`, `StandardTrainingStrategy`): sigma `sigmoid(n + μ)` with `μ` the same
    line in the token count as LTX-2's (`NFKMLXLTXVideoSigmaSampler`, no stretch, no uniform mix);
    `(1 − σ)·clean + σ·noise`; target `noise − clean`; a timestep per token, `round(1000·σ)` as an integer and
    0 on conditioning tokens, so the transformer takes `[B, S]` timesteps and modulates each token by its own;
    first-frame conditioning drawn once per batch (`random.random() < 0.1`); loss `mean(err²·mask) / mean(mask)`
    over the whole batch. The caption's padding is masked out of the cross-attention; the rotary reads
    `(8 / fps, 32, 32)`, fps 24 where a clip states none.
  - Optimizer: AdamW (torch defaults, weight decay 0.01) at 2e-4, clip 1, `LinearLR` 1 → 0.1. The reference
    trains a bfloat16 transformer under bfloat16 autocast; the recipe runs at the loaded type (float32 for the
    release, or a 4/8-bit QLoRA base through `network(directoryURL:quantizationBits:)`, which quantizes block by
    block). The low-VRAM recipe's gradient checkpointing is `recomputesBlocksInBackward` (on by default, the
    gradients bit-identical); attention runs through `NFKMLXBlockedAttention` in training.
  - Data adapter `trainingExample(video:frameRate:prompt:seed:)`: the trainer's preprocessing, a posterior draw
    (`latent_dist.sample()`: the encoder's one log-variance channel shared by every channel, clamped to
    [−30, 20]) normalized by the stored mean and std without the scaling factor, and T5 at 256 tokens with no
    mask into the encoder and the mask kept for the cross-attention.
  - Saved file (`saveAdapters(of:to:)`): the trainer's `_save_checkpoint` layout,
    `transformer.<module>.lora_A.weight` / `lora_B.weight`, plus diffusers' `lora_adapter_metadata` with the
    rank, alpha, and targets. The trainer's own file carries no alpha (diffusers 0.33's `save_lora_weights`
    writes only `format`), so it reads back at alpha = rank, which equals the reference's alpha 32 / rank 32.
    `NFKMLXLTXTransformer.holdAdapters(at:strengths:in:)` and the backend's `adapterURLs:` factory hold either.
  - Oracle `ltxv_loss` (the trainer's own `_setup_lora`, `_training_step`, `_save_checkpoint` over a tiny
    random transformer, rank 4, alpha 8, both matrices drawn): plain prediction
    0.9999999999397, loss 4.55191 against 4.551896, worst of 32 adapter gradients 0.9999999977; first frame
    conditioned 0.9999999999758, loss 2.7230802 against 2.723077, worst gradient 0.9999999992; sampler within
    5.97e-8 at 100 and 6000 tokens. The control, one timestep per clip, falls to 0.5879 against the trainer's
    prediction and holds 0.9999999999440 against the reference's own per-clip prediction. The trainer's saved
    file held beside the base reads 0.9999999999999998 against the alpha-equals-rank prediction; the recipe's
    file holds the trainer's keys and values exactly and reads back 0.9999999999397.
  - Released 0.9.0 transformer (`IK_VAL_LTX_TF`), three reference-recipe steps over a 49-frame 512×320 grid
    (1,120 tokens) and 256 caption tokens: float32 base build 7.69 GB, step peak
    9.92 GB, 4.8–6.0 s a step; 4-bit QLoRA build 1.62 GB peak, step peak 3.58 GB, 4.1–4.6 s a step, 29,360,128
    trainable parameters either way (2026-11-26, M1 Max).
  - Support level 3 since 2026-11-27 ([removal-candidates.md](../removal-candidates.md)): this step and the four
    reference-parity tests on the released 0.9.0 weights skip by default, and `IK_TEST_RETIRED=1` runs them. The
    oracle, the train → save → reload round trip, and the data-adapter test keep running.
- `NFKMLXLTX2TransformerNet` — the LTX-2 audio-video transformer (`LTX2VideoTransformer3DModel`,
  Lightricks). One transformer denoises a video latent and an AUDIO latent together, so a generated
  clip carries its own sound. The LTX-Video DiT above is the video-only ancestor; this is a different
  model, not a configuration of it. Each block runs SIX attentions: video self-attention, audio
  self-attention, video-over-text and audio-over-text cross attention, and the two cross-modal
  directions (`audio_to_video_attn`, where the video asks and the audio answers, and
  `video_to_audio_attn`). Both cross-modal attentions run at the AUDIO head geometry whichever way
  they point, so `audio_to_video_attn.to_q` is `[audioInner, inner]` and its `to_out.0` is
  `[inner, audioInner]`. Every attention takes an ACROSS-HEADS RMS norm — query and key are normalized
  over the whole projected width before the heads are split, not per head — and scales each head by
  `2 · sigmoid(to_gate_logits(query input))`, so a zero-initialized gate leaves the attention
  unchanged.

  Modulation is PixArt-alpha's adaptive-norm-single raised to ten heads. Six live on the model (video
  and audio timestep embeddings at nine parameters each, two cross-modal scale/shift heads at four,
  two cross-modal gates at one) and each block adds its own `scale_shift_table` on top, so a block's
  parameters are the per-layer DELTA of a vector computed once. Two traps sit in that arrangement: the
  block's parameter order is (shift, scale, gate) per set while the OUTPUT layer's two-entry table is
  (shift, scale) read off the EMBEDDED timestep rather than the expanded one, and the output's layer
  norm fixes its epsilon at 1e-6 instead of reading `norm_eps`. A third sits in the cross-modal pair:
  both directions read the SAME normalized streams, so the video's update must not be visible to the
  audio's.

  The rotary is the `split` kind — the channel axis of each head halves into a real and an imaginary
  block rather than interleaving adjacent pairs — and its frequencies are a LINEAR ramp in the
  exponent (`theta ^ linspace(0, 1, steps) · π / 2`), not the usual geometric ramp in the index. A
  token's position is the MIDPOINT of the pixel-space interval its patch covers, in seconds on the
  frame axis, shifted by the causal VAE's first-frame stride and clamped at zero; the axes are
  interleaved per token rather than blocked, and the leading channels pad with an identity rotation.
  Reference parity against diffusers at a tiny random configuration on the first numeric run, in BOTH
  released arrangements: LTX-2.3's video velocity 0.9999999999996182 and audio 0.9999999999999584,
  LTX-2.5's 0.9999999999996512 and 0.9999999999996835, with the rotary cosine exact and its sine
  0.9999999999999996. LTX-2.0's arrangement is measured too (0.999999999999749), because its caption
  projections and LTX-2.5's keyframe embedding are paths no other measured configuration exercises.
  Oracle `run_ltx2` (no checkpoint, the `qwenimage` environment), `IK_PARITY_LTX2`. Held to the
  released headers by shape on LTX-2.3 22B, 4186 tensors, 0 missing / mismatched / unaccounted.

  **LTX-2.5 versus LTX-2.3.** LTX-2.5's transformer (`Lightricks/LTX-2.5-Diffusers`, read 2026-10-31 once the
  gate was accepted) is LTX-2.3's geometry with two switches set: the video feed-forward drops its bias, and
  a learned absolute-position embedding marks generated-keyframe tokens (`use_keyframes_abs_pos_embedding`;
  text-to-video marks none, so the embedding is carried and unread there). The prompt modulation stays
  timestep-dependent (`use_prompt_adaln_single` true), as in LTX-2.3. `.ltx25` is that configuration, held
  to the released headers by shape (4091 tensors: LTX-2.3's 4186 less the 96 feed-forward biases, plus the
  keyframe embedding). The oracle's `l25` arrangement also turns the prompt modulation off, a path no
  release sets, so the arithmetic of all three switches is measured.
  `configuration(fromHuggingFace:)` REFUSES BY NAME
  every arrangement it does not build, rather than ignoring the field: the interleaved rotary, the text
  cross-attention modulation turned off (that arrangement carries six modulation parameters instead of
  nine, and a module built for nine would read the wrong slices of a vector that still loaded), the
  attention gates turned off, a per-head `qk_norm`, affine normalizations, and any activation but the
  tanh-approximate GELU. Without the refusal the gate case would surface as a missing `to_gate_logits`
  at load rather than as the configuration that asked for it.

  The sampler's guidance passes reach the forward through switches with no weights behind them, each
  measured against the reference (`run_reference.py ltx2_guidance`, `IK_PARITY_LTX2_GUIDANCE`): a text
  mask turned into a `-10000` additive bias (video velocity 0.9999999999995736), the cross timestep, where
  each modality's cross-modal modulation reads the other modality's sigma (0.9999999999995539),
  spatio-temporal guidance, where the listed blocks' two self-attentions return their value projection,
  still gated and projected out (0.9999999999996152), and modality isolation, which skips both
  cross-modal attentions (0.9999999999995779). Only the whole-batch perturbation is built: the pipeline's
  perturbed pass is a batch of one, so the reference's per-element `lerp` mask is never partial.
  `predictions(_:frames:height:width:audioFrames:fps:crossTimestep:)` runs several passes block by block,
  so a streamed block (`NFKMLXLayerStream`, `layerStream`) is read once a step for the guided pair, the
  perturbed pass, and the isolated pass together.

- The LTX-2 stages around the transformer, each at reference parity against diffusers at a tiny random
  configuration on the first numeric run, and held to the released LTX-2.3 headers by shape
  (`shapes.py diffusers/LTX-2.3-Diffusers <dir> <component>`, `testLTX2StagesMatchTheReleasedShapes`):
  - On the released LTX-2.3 weights, each stage through its public loader at float32 against diffusers at
    float32 over the same stored bfloat16 (`ltx2_real_decoders`, `ltx2_real_connectors`, `IK_PARITY_LTX2_REAL_*`,
    `IK_VAL_LTX2_3`; inputs drawn in the latents' own distribution, 128 left-padded text tokens): video
    decode 0.9999999999934395, mel 0.9999999999999277, 48 kHz waveform 0.9999999999782688, connectors video
    text 0.9999999999817721, audio 0.9999999999923238.
  - `NFKMLXLTX2VideoDecoderNet` (`AutoencoderKLLTX2Video`, decoder only; generation never encodes). LTX-Video
    0.9.5's shape with an affine-free per-pixel RMS norm computed with a square root (eps 1e-8), an
    affine LayerNorm before the plain 1×1×1 shortcut convolution where a resnet changes width, and time
    padded by replicating the edge frames on both sides, the release decoding non-causally. Each up block's
    shuffle factor divides the width after the depth-to-space step, so the released four blocks run at
    1024 → 512 → 512 → 256 → 128 channels. The patch unshuffle pairs the LAST patch axis with height. Decoded
    clip 0.9999999999991949 in the released arrangement, 0.9999999999987124 with residual upsamplers and
    reflected padding (`run_reference.py ltx2_video_vae`, `IK_PARITY_LTX2_VIDEO_VAE`), every seam from
    `conv_in` through `norm_out` above 0.99999999999932. 84 decoder tensors, 0 missing / mismatched /
    unaccounted. The latents' per-channel mean and standard deviation load with it.
  - `NFKMLXLTX2AudioDecoderNet` (`AutoencoderKLLTX2Audio`, decoder only). Time is the height axis and the
    mel bins the width; every convolution pads the whole `kernel − 1` on the past side of time and splits
    the mel padding; an upsample doubles both axes by nearest neighbour, convolves, and drops the first
    time row, so `T` latent frames decode to `4 T − 3` mel frames. Decoded mel 0.9999999999995411
    (`ltx2_audio_vae`, `IK_PARITY_LTX2_AUDIO_VAE`). 56 decoder tensors, 0 missing / mismatched / unaccounted.
    The latents' statistics have the PACKED width (`latent_channels · mel_bins / 4`, 128), so the pipeline
    denormalizes before unpacking.
  - `NFKMLXLTX2VocoderNet` (`LTX2VocoderWithBWE`). A BigVGAN-style generator to 16 kHz, a causal STFT (left
    padding `window − hop`) and mel filterbank whose bases the checkpoint stores, a second generator to a
    48 kHz residual, and a fixed Hann-windowed sinc resampler for the skip, clamped. Snake-beta with α and β
    stored as logarithms, inside a 2x anti-aliased up-activate-down step whose Kaiser filters the checkpoint
    also stores; the resampler's filter is not stored and is computed (0.9999999999999913 against the
    reference's). Waveform 0.999999999999905 (`ltx2_vocoder`, `IK_PARITY_LTX2_VOCODER`), the base waveform
    0.9999999999998893 and the extension's log-mel 0.9999999999999956. 1226 tensors read; the inverse STFT
    basis is stored and never read.
  - `NFKMLXLTX2ConnectorsNet` (`LTX2TextConnectors`, LTX-2.3's per-modality projections). Each token's
    hidden state at every encoder layer is RMS-normed per layer, scaled by `sqrt(width / hidden)` and
    projected per modality; the valid tokens move to the front, the tail fills with the learnable
    registers indexed by absolute position, and an 8-layer gated transformer with a split rotary at
    `i / 4096` follows. After the fill the transformer's text mask is all ones. Video text
    0.9999999999999744, audio 0.9999999999999788, with a left-padded row and a full row
    (`ltx2_connectors`, `IK_PARITY_LTX2_CONNECTORS`). 262 tensors. LTX-2.0's shared projection, connectors
    without registers, the interleaved rotary and causal positions are refused by name.
- `NFKMLXLTX2Pipeline` and `NFKMLXLTX2Generator` — LTX-2 text-to-video-and-audio end to end. The text
  encoder runs over the prompt's REAL tokens only: the reference left-pads to 1024 and masks the padding,
  no real token attends to padding, and the registers replace the padded rows, so only the rotary's
  absolute offset differs, which the attention scores do not depend on. A step runs the guided pair
  (negative first), the perturbed pass (block 28 by default, `min(28, layers − 1)`), and the isolated pass;
  the predictions combine in x0 space with classifier-free guidance per modality (video 3, audio 7),
  spatio-temporal guidance 1, modality guidance 3, and the 0.7 rescale against the conditional prediction's
  UNBIASED standard deviation, then return to a velocity for the Euler step of two identical flow schedules
  (`.ltxVideoPipeline`, every pass's timestep `1000 σ`). Measured whole at tiny configurations of every stage
  from injected starting noise (`ltx2_pipeline`, `IK_PARITY_LTX2_PIPELINE`, three steps): text states from
  token ids 0.99999999999999 / 0.9999999999999495, connector streams 0.9999999999999266 / 0.9999999999999686,
  final video latent 0.9999999999997726, final audio latent 0.9999999999998175, clip 0.9999999999993114, mel
  0.9999999999990724, waveform 0.9999999999988513. A tiny release written to disk runs through the public
  directory factory and the backend (`testATinyReleaseGeneratesAClipWithItsSoundtrack`), and a transformer
  whose blocks stream from that release gives the held one's velocities to 1e-12.

  The generator stages the Gemma text encoder, the connectors, and the transformer with both decoders and
  the vocoder, and streams the transformer's blocks and the text encoder's layers where a stage does not
  fit alone (`NFKMLXResidencyBudget.plan`, three stages). The transformer loads as published (bfloat16) or
  at float32 through the precision option, and takes a runtime weight quantization where it is held whole;
  a quantization with streamed blocks is refused. The text encoder loads at bfloat16 and widens to float32
  where the budget holds it; Gemma 3 (LTX-2.3) and Gemma 4, dense and unified (LTX-2.5), are read. The
  backend writes the clip as a QuickTime movie whose 16-bit PCM audio track is the soundtrack
  (`NFKMLXVideoFile.write(_:framesPerSecond:soundtrack:to:)`) and the soundtrack alone as a 48 kHz WAV.
  Memory, measured from the LTX-2.3 headers: text encoder 24.4 GB at bfloat16 (48.7 GB float32), connectors
  6.3 GB, transformer and decoders 41.6 GB as published (79.6 GB at float32); the download is 94.9 GB. A
  512 GB Mac holds every stage resident at float32.

  **LTX-2.5.** `Lightricks/LTX-2.5-Diffusers` ships the same component layout. Its autoencoders and vocoder
  are LTX-2.3's files byte for byte (the same LFS sha256), so their released-weight figures above are
  LTX-2.5's too. Its connectors keep LTX-2.3's configuration with retrained weights, and its text encoder is
  Gemma 4 12B (`gemma4_unified_text`, 48 layers, 49 states), which the generator reads through
  `NFKMLXGemma4UnifiedNet`. Held to the released headers by shape: transformer 4091, text decoder 666 (the
  vision tower unread), connectors 262 tensors, 0 missing / mismatched / unaccounted
  (`testLTX25StagesMatchTheReleasedShapes`). The default `transformer/` is the DISTILLED transformer, and the
  release's scheduler turns dynamic shifting and the terminal stretch off so that the distilled sigma
  schedule (`DISTILLED_SIGMA_VALUES`, eight sigmas, `NFKMLXLTX2Generator.distilledSigmas`) is used as given,
  unguided: classifier-free guidance 1, spatio-temporal guidance 0, modality guidance 1. The generator reads
  `scheduler/scheduler_config.json` and takes those defaults for LTX-2.5;
  `NFKMLXFlowMatchScheduler.setTimesteps(sigmas:sequenceLength:)` warps a caller's ramp as the reference's
  `set_timesteps(sigmas:)` does. Measured in that arrangement at tiny configurations of every stage
  (`ltx2_pipeline25`, `IK_PARITY_LTX2_PIPELINE25`, three of the distilled sigmas, one transformer pass a
  step): sigmas exact, final video latent 0.9999999999999916, clip 0.9999999999995777, waveform
  0.99999999999915. Download 70.1 GB; held as published the stages are 23.9 GB (text encoder), 6.3 GB
  (connectors), and 41.6 GB (transformer, decoders, vocoder), and every stage fits a 512 GB Mac resident at
  float32.

  **What the backend declares** follows the loaded release: the step count where the generator holds no fixed
  sigmas, and the diffusion decoder, the two-stage refinement, the temporal upsampler, and the prompt enhancer
  where the release directory holds them. DFR, its keyframe image (`NFKInputImage`) included, runs on `ltx-2.5`
  alone; another variant refuses it before a stage loads. A request without a frame count takes the duration
  head's length on LTX-2.5.

  **The distilled sampler: diffusers and ltx-pipelines disagree** (checked 2026-12-02). The port steps the
  distilled transformer with plain Euler, as diffusers does. The release's scheduler is
  `FlowMatchEulerDiscreteScheduler` with `stochastic_sampling` false, unchanged from 4791a11 through 6c8059af
  (2026-11-30). The model card's distilled snippets and `LTX2DFRPipeline`'s stages 1 and 2 and its epilogue
  step it as given. Lightricks' ltx-pipelines samples the same checkpoint generation ancestrally. From its
  1.4.0 release (2026-09-29, unchanged at `main` c3a7efb1, 2026-11-24), `DistilledPipeline` and `DFRPipeline`
  read the transformer checkpoint's `model_version` metadata (`should_use_ancestral_sampler`, from 2.5). They
  then run every distilled pass through `euler_ancestral_denoising_loop` at `eta` 1 and `s_noise` 1: both
  stages of the two-stage recipe, and DFR's stages 1 and 2 and its epilogue. The changelog states that output
  for those checkpoints changes. DFR's temporal tiles stay at `eta` 0.5 in both references. The native
  checkpoints (`Lightricks/LTX-2.5` at 69ecadd: the distilled and dev transformers and the distilled LoRA)
  state `model_version` 2.5.0, so ltx-pipelines samples them ancestrally. The diffusers shards carry only
  `format: pt`, and ltx-pipelines does not read the diffusers layout. The port therefore matches diffusers'
  sampler and not ltx-pipelines' sampler for this checkpoint.

  The ancestral step is `ltx_core`'s `EulerAncestralDiffusionStep`, with `α = 1 − σ`:
  - `σ↓ = σₙ (1 + (σₙ / σ − 1) η)`, which is `σₙ² / σ` at `η` 1;
  - `x ← (σ↓ / σ) x + (1 − σ↓ / σ) x̂₀`;
  - `x ← (αₙ / α↓) x + s_noise · √max(σₙ² − σ↓² αₙ² / α↓², 0) · ε`;
  - a terminal zero sigma returns `x̂₀`.

  Each pass seeds its own generator (the seed plus 10000 for stage 1, 20000 for stage 2, and 30000 for DFR's
  epilogue). Each step draws `ε` at bfloat16, video before audio. The conditioning mask is re-applied after
  the renoise, and the state is rounded to bfloat16 after each step, as the reference's plain Euler loop also
  does. `NFKMLXLTX2AncestralScheduler` (DFR's temporal round, held to diffusers' `LTXEulerAncestralRFScheduler`)
  computes the same step, except that it adds 1e-12 to `α↓` in its two denominators and ltx-core does not.
  Noise from two frameworks never matches draw for draw, so a parity oracle injects `ε`.

  The option (`NFKMLXLTX2Generator.sampler`, request key `NFKMLXLTX2ParameterKey.sampler`, catalog option
  "Sampler") steps every distilled pass ancestrally at `eta` 1: the single-stage default, both stages of the
  two-stage recipe, and DFR's stages 1 and 2 and its epilogue. Plain Euler stays the default, because
  `Lightricks/LTX-2.5-Diffusers`, the release the port reads, names it. Each pass draws from its own key, the
  seed plus the reference's offset (`NFKMLXLTX2Generator.AncestralSeedOffset`), video before audio, at
  float32 from MLX's generator. `NFKMLXLTX2Pipeline.denoise`, `refine`, and `NFKMLXLTX2DFR.dfrPass` take an
  `NFKMLXLTX2AncestralSampling` (`eta` and the noise closure). DFR's temporal rounds keep `eta` 0.5 under
  either sampler. The switch also steps the guided releases (`ltx-2.5-full`, LTX-2.3) ancestrally;
  ltx-pipelines samples only its `model_version` 2.5 distilled passes this way.
  - `testLTX25AncestralSamplingMatchesLTXPipelines` (`IK_PARITY_LTX2_ANCESTRAL`, oracle `ltx2_ancestral` in
    the `ltxtrain` environment): ltx-pipelines' own `euler_ancestral_denoising_loop` at `eta` 1 and seed
    59 + 10000 drives the tiny diffusers transformer of `ltx2_pipeline25` with each step's recorded call, at
    float32 state, and records every `ε` it draws. The port replays the four draws and the starting states:
    video 0.9999999999999873, audio 0.9999999999999939 after the last step. Stage 2 runs the same `denoise` through
    `refine`.
  - DFR's unfrozen soundtrack under the ancestral sampler (`testTheAncestralSamplerStepsADFRPassAndItsSoundtrack`):
    `eta` 0 reproduces the Euler pass exactly and draws nothing; `eta` 1 draws video then audio per step.
    DFR's video renoise is the temporal round's step, measured there.
  - ltx-pipelines rounds the state to bfloat16 after every step and draws `ε` at bfloat16. The port keeps the
    state at float32 between steps, as diffusers does.

  The generator tells the releases apart by the transformer's two switches, and the registry refuses one
  release's directory under the other's name.

- LTX-2.5's decode-side components (`Lightricks/LTX-2.5-Diffusers` at 4791a11, `NFKMLXLTX2DecodeTests`), each
  behind an `@objc` generator switch that is off by default, with request keys in `NFKMLXLTX2ParameterKey`;
  a download of `.ltx25` fetches all three folders (2.1 GB):
  - `NFKMLXLTX2DiffusionDecoderNet` (`LTX2VideoDiffusionDecoderModel`, `diffusion_decoder/`, 408 tensors),
    the default decode of LTX-2.5's modular pipeline, `decodesWithDiffusionDecoder`. It reads the
    autoencoder's latent space and is itself a diffusion model. Four deterministic stages of 3-D
    neighborhood-attention blocks, each a linear expansion and a channels-last depth-to-space shuffle after
    it, build a context volume (2048 → 1024 → 512 → 512 → 256 channels); stage 5 denoises 4×4-patchified
    pixels against it, modulated by one shared adaptive norm of the timestep (seven chunks, of which the
    two scale/shift pairs are read; the residuals are ungated because the release folds its static gates
    into the following weights) plus each block's table. The release predicts x0 in ONE step from pure
    noise, so the decode is a single stage-5 pass. Traps: the neighborhood window is NATTEN's, centered and
    shifted INWARD at the border so it always holds `kernel` positions (a truncated window is wrong at
    every edge); the last latent frame is replicated `2 ⌊kT / 2⌋` times before stage 1 and the
    `16` frames those become are cropped before stage 5; the rotary is absolute over the tensor's own
    indices, interleaved pairs, split `(headDim / 4) / 2 · 2` to time and the rest halved (16 / 24 / 24 at
    64); the query is RMS-normed per head, THEN scaled, then rotated; the patch packs `(channel, width
    offset, height offset)`. The attention runs a block of 8 queries per axis against the box their
    windows span, the width blocks of a row batched under one boolean mask. The reference's own tiled
    decode is built (768 × 768 pixels and 80 frames, strides 704 and 56, a remnant shorter than both
    remaining windows merged into the tile before it), and it blends IN PLACE: a tile's blended form is
    what the next tile blends from. One-step x0 tiles each draw their own noise; a multi-step decode
    slices one canvas. Tiling is on by default (`tilesDiffusionDecode`). Measured at a tiny random
    configuration with windows unequal per axis (`run_reference.py ltx2_diffusion_decoder`,
    `IK_PARITY_LTX2_DIFFUSION_DECODER`): every seam of the deterministic stages and the stage-5 blocks,
    from `conv_in` (1.0), at or above 0.99999999999767, the embedded timestep 0.9999999995635336 and the
    shared modulation 0.9999999998607301, the one-step decode 0.9999999999977981, three x0 steps 0.999999999998976, two
    velocity steps 0.9999999999998208, the tiled one-step decode 0.9999999999976376 and the tiled three-step decode
    0.9999999999988882, every draw in the reference's order. On the released weights at float32 over the stored
    bfloat16 (`ltx2_real_diffusion_decoder`, `IK_PARITY_LTX2_REAL_DIFFUSION_DECODER`, `IK_VAL_LTX2_5_DECODE`;
    a 3 × 7 × 7 latent in the decoder's own statistics, 17 frames at 224 × 224): context 0.9999999999988719,
    decode 0.9999999999995941. The reference's FlexAttention path is uncompiled on the CPU and materializes
    the full score matrix, so that oracle runs the reference's projections through a row-blocked dense-mask
    processor, whose agreement with the reference's own processor the tiny record holds (cosine 1.0). The
    latent statistics it carries equal the autoencoder's.
  - The keyframe-aware decode (diffusers 16eb5cc4, PR #15244; `decode(_:keyframes:steps:tiling:noise:)` with
    `NFKMLXLTX2DecodeKeyframes`, `decodeLatent(_:keyframes:tiling:noise:)`) anchors the decode on
    single-frame latent planes at known pixel frames, each the latent of a one-frame clip on the decoded
    latent's grid. `decoder.type_emb`, the keyframe tag, is added to the planes before the shared `conv_in`;
    the release's config gained `decoder_keyframe_type_embedding` at 6c8059af and the pinned 4791a11 lacks
    it, so the loader turns the tag on from the tensor, as ltx-core reads it, and all 408 tensors are read.
    The planes share every weight with the video and meet it only in a joint neighborhood attention, one
    softmax per query, whose windows are centered and CLAMPED (keys past the volume masked, never shifted
    inward, so no axis needs its kernel's length). A video query reads its window plus the same height ×
    width window on its two nearest planes, ranked by `(|Δt|, plane index)`; a frame before every plane
    reads the first-ranked plane alone. A plane query reads its own plane's window plus the same window on
    its two nearest video frames (ghost frames included) and no other plane. A plane's rotary time is the
    center `(f + (r − 1) / 2) / r` of the stage cell holding pixel frame `f`, frame 0 alone in cell 0, with
    `r` the temporal upsampling still to come (8, 8, 4, 2, 1); its height and width positions are the
    grid's. Planes upsample as one-frame clips with the leading frame dropped, so their count holds. Stage 5
    denoises one pixel frame per plane against the planes' own context under the same modulation, its noise
    drawn after the video's, and discards it. A tiled decode carries the planes inside a temporal tile's
    pixel span plus the nearest one on each side, rebases their times on the tile's first cell and first
    pixel frame (two origins, never one scaled), crops them as the video is cropped, and draws their noise
    after each tile's video noise. Traps: the first-plane rule is diffusers' ("matching Lightricks' current
    reference decoder"); published ltx-core (e98f6d9, main c3a7efb1) gives those frames their two nearest
    planes, and the port follows diffusers. Planes keep their order: the tie-break is the plane index.
    Measured at the tiny configuration with the tag (`run_reference.py ltx2_keyframe_decode`,
    `IK_PARITY_LTX2_KEYFRAME_DECODE`; the `qwenimage` env loads diffusers 16eb5cc4's decoder file over its
    installed diffusers): decoded video 0.9999999999975943 (planes at pixel frames 12, 8, 20, one x0 step),
    0.9999999999988681 (three x0 steps), 0.9999999999997927 (two velocity steps), 0.9999999999975532 (batch
    2, plane 0); tiled 0.999999999997646 (one step) and 0.9999999999989178 (three steps); the worst seam is
    the stage-5 block output on the batch-2 decode at 0.9999999999975177, every plane seam ≥
    0.999999999998089; the joint attention alone ≥ 0.999999999999975. Controls: the decode without planes
    separates to 0.9631167387629082, the planes without the tag (`type_emb` zeroed) to 0.9748158504149104,
    and ltx-core's slot rule on the joint attention, on the frames before the first plane, to
    0.8422841935043375. On the released weights at float32 over the stored bfloat16
    (`ltx2_real_keyframe_decode`, `IK_PARITY_LTX2_REAL_KEYFRAME_DECODE`, `IK_VAL_LTX2_5_DECODE`; a 3 × 7 × 7
    latent and planes at pixel frames 12 and 4, all in the decoder's own statistics, the reference's own CPU
    joint attention): features 0.9999999999991404, plane features 0.9999999999991934, context
    0.9999999999989096, plane context 0.9999999999992414, one-step decode 0.9999999999994885 (17 frames at
    224 × 224); the decode without planes separates to 0.9807950190050947. Under DFR with
    `decodesWithDiffusionDecoder`, the generator decodes on the last pass's keyframes (the epilogue's are
    its rebuilt guidance planes) whose positions lie inside the trimmed clip, dropping the rest as
    ltx-pipelines' `decode_keyframes_from_slots` does; diffusers' DFR recipe hands `out3.keyframes` and
    `out3.keyframe_positions` to the decode.
  - `NFKMLXLTX2LatentUpsamplerNet` (`LTX2LatentUpsamplerModel`): `latent_upsampler/` (spatial ×2, 1024
    wide, 72 tensors, `.ltx25Spatial`) and `temporal_latent_upsampler/` (temporal ×2, 512 wide, 72 tensors,
    `.ltx25Temporal`). An input convolution, group norm and SiLU, four residual blocks, the upsampler, four
    more, and an output convolution, all on DENORMALIZED latents. The spatial upsampler convolves each frame
    to four times its width and shuffles `(channel, row, column)`; the temporal one convolves in 3-D to
    twice its width, shuffles into time, and drops the first frame (`F` → `2 F − 1`). The rational
    resampler (×0.75, 1.5, 2, 4: a `num²` convolution, a `num × num` shuffle, the normalized 5 × 5
    binomial blur at stride `den`) and the spatiotemporal ×2 are built and measured though no release
    ships them; the per-frame 2-D arrangement (`dims` 2) is refused by name. Tiny random configurations
    (`ltx2_latent_upsampler`, `IK_PARITY_LTX2_LATENT_UPSAMPLER`): spatial 0.9999999999992167, temporal
    0.9999999999992316, rational 0.9999999999990391, spatiotemporal 0.9999999999990113. The blur kernel is a fixed
    buffer, so the oracle restores it after drawing the weights. Released weights: spatial
    0.9999999999958689, temporal 0.9999999999915022.
  - The two-stage distilled recipe, `refinesUpsampled` (the release README's): stage 1 at half the width
    and height over the distilled sigmas, the spatial upsampler on its denormalized latent, then stage 2
    renoises the upsampled video latent AND stage 1's audio latent at `noise_scale` (the first stage-2
    sigma) and samples `STAGE_2_DISTILLED_SIGMA_VALUES` (`NFKMLXLTX2Pipeline.refinementSigmas`, 0.909375 /
    0.725 / 0.421875) with stage 1's prompt streams and guidance (`NFKMLXLTX2Pipeline.refine`). The
    temporal upsampler runs on the final latent where `upsamplesTemporally` is set, and the clip plays at
    twice the frame rate (`outputFrameRate`); the reference's own temporal round
    (`LTX2DFRTemporalRefinePipeline`: keyframe-seamed tiles, an ancestral sampler, a carried keyframe bag)
    is not built, so the doubled latent decodes as `LTX2LatentUpsamplePipeline` decodes it. Measured whole
    at tiny configurations of every stage in LTX-2.5's arrangement with the reference's noise
    (`ltx2_two_stage`, `IK_PARITY_LTX2_TWO_STAGE`): stage 1's video latent 0.9999999999999916, the upsampled
    latent 0.9999999999996345, stage 2's video latent 0.9999999999999934 and audio latent 0.9999999999999963,
    the autoencoder's clip 0.9999999999992796, waveform 0.9999999999990412, the diffusion decode of the
    stage-2 latent 0.9999999999995791, the temporal latent 0.9999999999992552 and its clip
    0.9999999999982218. A tiny release written to disk runs every path through the directory factory and
    the backend's request keys (`testATinyLTX25ReleaseRunsEveryDecodePath`).
  - The generator loads the upsamplers at float32 inside the transformer stage and the diffusion decoder
    at float32 as a fourth stage, after the transformer is released; the residency plan and the catalog's
    load plan count them so (upsamplers 2.5 GB, decoder 1.7 GB). Customization: untrainable here
    (`mlx-customization-ledger.md`).

- LTX-2.5's Diffusion Fidelity Rendering (DFR), the 1080p recipe of the diffusers LTX-2 docs
  (`LTX2DFRPipeline`, `LTX2DFRTemporalRefinePipeline`, `dfr_layout`, `LTXEulerAncestralRFScheduler`), opt-in through
  `NFKMLXLTX2Generator.rendersWithDFR` with `dfrTemporalRounds` (0–2) and `dfrEpilogue`, and the request keys
  `NFKMLXLTX2ParameterKey.dfr`, `.dfrTemporalRounds`, `.dfrEpilogue` (`NFKMLXLTX2DFRTests`):
  - A DFR pass (`NFKMLXLTX2Pipeline.dfrPass`) denoises a packed sequence `[grid | keyframes | slots | reference]`.
    The request pads to whole keyframe segments of 24 or 32 frames, whichever pads least (the longer on a tie,
    `NFKMLXLTX2DFRLayout.canvas`), and a slot, one latent frame of tokens positioned at ONE pixel frame and
    marked with the release's keyframe embedding, is generated at each segment end. A token held at strength `s`
    sees the noise level `(1 − s) t`; each step forms x0 with each token's own sigma, blends the held tokens back
    to their clean content, and steps the shared schedule unguided. Appended tokens carry explicit intervals
    (`NFKMLXLTX2VideoCoordinates`, the transformer's `videoCoordinates`): a keyframe's frame axis starts at its
    pixel frame without the causal shift and lasts one pixel frame, the reference keeps the grid's coordinates
    with its spatial axes scaled by 2. The grid's first latent frame is marked as a slot is. Every pass runs the
    audio stream for the cross-modal attention; stage 2 renoises stage 1's audio and samples it, and the
    shipped soundtrack is stage 1's, cut to the clip.
  - The recipe: stage 1 at half size over the distilled sigmas; the spatial upsampler over its video and its
    slots; stage 2 at the full size over the stage-2 sigmas, seeded from both, with the detailing IC-LoRA at
    weight 0.5 and stage 1's video as the reference; one temporal round per frame-rate doubling; and the third
    spatial stage. Above 30 fps the rotary is conditioned at 60 and the frames play at the doubled rate.
  - A temporal round (`NFKMLXLTX2Pipeline.temporalRound`) doubles the canvas `N → 2 (N − 1) + 1` with the
    temporal upsampler (on latents normalized and denormalized again around it, as the reference round-trips
    them), cuts `2^round` tiles on the keyframe seams with a run-up of one segment plus the seam
    (`temporalTiles`), pins each tile's carried seams at 0.95, invents a slot mid-segment seeded from the
    nearest latent frame (Python's half-to-even rounding), and denoises the tile over the distilled schedule's
    tail (0.975 … 0.421875) with the Euler-ancestral rectified-flow sampler at eta 0.5
    (`NFKMLXLTX2AncestralScheduler`), whose renoise re-applies the blend. The frozen stage-1 audio is cut to each
    tile's playback window and linearly resampled to its token count (`audioWindow`). The tiles stitch by
    dropping each later tile's run-up; the carried keyframes merge with the new slots, the first tile's slot
    winning a position two tiles share.
  - The epilogue rebuilds the carried keyframes through RGB, each plane decoded alone, rounded to bytes,
    stretched x2 by Pillow's Lanczos, and encoded to the posterior's mean (`rebuiltKeyframes`;
    `NFKMLXPillowLanczos` is Pillow's `ImagingResample` to the integer: double-precision taps quantized to
    22-bit fixed point, a byte rounding after each axis, width first), pins them clean, and steps a single canvas
    in 2 x 2 x `2^rounds` tiles (`epilogueTiles`, `tokenPlan`): height and width split with a 12-cell trapezoidal
    overlap, frames cut on the last round's seams, each appended token kept by every tile its interval overlaps
    at weight `1 / n`, each tile's coordinates rebased on its first grid token. The epilogue's audio is frozen.
  - The detailing IC-LoRA (`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`, gated, 960 tensors at rank
    32 on every block's video self-attention, text attention, and feed-forward, no `alpha`) loads through
    `NFKMLXLTX2LoRA`, which renames Lightricks' keys as diffusers' `_convert_non_diffusers_ltx2_lora_to_diffusers`
    does and places `NFKMLXLoRALinear` adapters whose `strength` the recipe sets per pass (peft's adapter weight,
    0 skips the detour). Without the IC-LoRA loaded, stage 2 and the epilogue run without it and without the
    reference.
  - Image conditions (`NFKMLXLTX2ImageCondition`, `imageConditions`, `firstFrameImage`, `NFKInputImage`): each
    still resized to cover a pass with torch's bilinear interpolation (`align_corners=False`, no antialiasing,
    the column pass inside the row pass), center-cropped, and encoded at that pass's size; latent 0 replaces the
    first frames in place, any other latent appends at `8 (i − 1) + 1`, and a round places it at `2^round` times
    that, rebased per tile. The reference's optional H.264 re-compression of a still (libx264 at CRF 18, PyAV)
    is not built: a still conditions as the reference's `crf=0` conditions it.
  - Measured against the reference's own pipelines at tiny random configurations of every stage with every draw
    the reference makes (`run_reference.py ltx2_dfr`, the `ltxtrain` env for peft, `IK_PARITY_LTX2_DFR`), each
    stage from the reference's inputs: text-to-video stage 1 video latent 0.9999999999999913 (its first
    transformer call's sequence, keyframe marks, timesteps, and coordinates exact, prediction
    0.9999999999994067), the upsampled video 0.9999999999992104, stage 2 with the LoRA 0.9999999999999909, the
    round 0.9999999999999807, the epilogue 0.9999999999999828; conditioned on two stills, stage 1 0.9999999999993815, stage 2
    0.9999999999994055, the round 0.9999999999995662, the epilogue 0.9999999999994383; the whole recipe chained on its own outputs 0.9999999999998965. The epilogue's
    rebuilt keyframes hold at 0.9999999800196505, their floor: the Lanczos matches Pillow to the byte on the
    reference's own bytes, 39 of 442368 of the decoded bytes land one level apart where the decode's last ulp crosses
    a half, and encoding the reference's stretched bytes gives its keyframes at 0.99999999999844 or better.
    The released IC-LoRA is held to `.ltx25`'s layers by its header inventory (all 960 tensors on 480 layers)
    and loads through the public loader.
  - The IC-LoRA on the released distilled transformer (`run_reference.py ltx2_real_dfr_lora`,
    `IK_PARITY_LTX2_REAL_DFR_LORA`, the `ltxtrain` env): DFR stage 2's first transformer call on a 49-frame
    192 × 256 canvas (516 video tokens: the grid, one slot, the half-size reference) with the adapter at 0.5 and
    off, diffusers' transformer built on the meta device and read a block at a time, every block streamed on
    the port's side. The adapter moves the prediction to cosine 0.920 against the one without it. Float32 from
    the stored bfloat16: prediction 0.9999999961029445, without the adapter 0.9999999986185277, the adapter's
    contribution (their difference) 0.9999999684787994, audio 0.9999999998024974, every block's video stream
    0.999999999895361 or better and audio 0.999999999875085 or better. Bfloat16 against the reference's
    bfloat16: prediction 0.9947716900166145, without the adapter 0.994996937380083, contribution
    0.9318236471293128, inside the reference's own bfloat16-against-float32 floor (0.9850993612530495,
    0.9873454490433559, 0.8283196581302352), each gap at most 0.40 of the floor's.
  - The float32 bar of that call is the reference's own distance from its float64 run (`run_reference.py
    ltx2_real_dfr_lora_spread`, `IK_PARITY_LTX2_REAL_DFR_LORA_SPREAD`). As 1 - cosine, the port and then the
    reference's float32: prediction 3.30e-9 and 3.51e-9, audio 3.37e-10 and 4.18e-10, without the adapter 1.21e-9
    and 1.92e-9, the contribution 2.78e-8 and 3.17e-8.
    - The float64 run keeps the rotary and sinusoidal tables at float32. With those in float64 too, the reference's
      float32 stands 9.5e-4 from it on the contribution, and that distance hides the rest of the arithmetic.
    - The order of the matrix products' sums makes nearly all of the reference's distance. Rerun with float64
      products it stands 2.0e-10 from the float64 run, and with 8- to 64-wide float32 tiles 5.7e-10 to 1.7e-9.
    - Against the reference's float32, four of its ten reruns in other orders move the contribution by more than the
      port's 3.16e-8, up to 3.44e-8.
    - mlx core 0.32.5 forms the exponential of `sigmoid` and `silu` with `metal::precise::exp` (mlx#4461). That is
      the whole change from core 0.32.2 here: with the earlier formula in both, the output is identical to 0.32.2's.
      Against the reference's float32 the contribution went from 2.79e-8 to 3.16e-8. Against the float64 run it
      went from 2.80e-8 to 2.78e-8.
  - The adapters (`NFKMLXLTX2LoRA.apply`) take their shape from the file, checked against the layer or, for a
    streamed block's empty placeholder, the release's stored weight; they stay resident while the stream reads
    the block in its turn. Their halves are held at the transformer's compute type and a float layer's sum is
    cast back to it, peft's arrangement: diffusers' `inject_adapter_in_model` does not upcast, so peft moves
    the halves to the base layer's type. A meta-device base gives peft no type to move them to, so the oracle
    sets each half from the file itself and checks peft's block-0 output against `base + scaling · B(A x)`.
  - DFR runs on the distilled `ltx-2.5` only (`ltx-2.5-full` samples a different schedule). Customization: the
    recipe is glue over stages listed in `mlx-customization-ledger.md`.

- **LTX-2.5's full transformer** (`NFKMLXLTX2Variant.ltx25Full`, registry `ltx-2.5-full`). `transformer_full/`
  is the SFT transformer in the distilled one's arrangement, outside `model_index.json`. The variant
  factories (`generatorWithDirectoryURL:variant:residency:error:`, the download peers) read that folder in
  place of `transformer/`, turn the static scheduler's dynamic shifting back on from its `base_shift` with a
  terminal stretch to 0.1 (the release README's override), and sample guided at the pipeline's defaults; a
  download fetches `transformer_full/` and not `transformer/`. Its catalog family is `ltx-2-full`, whose
  load plan stages `transformer_full`. That schedule is LTX-2.3's own arrangement, which the LTX-2.3 pipeline
  record measures (`testTheFullTransformerVariantReadsItsOwnFolder` checks the wiring).
- **LTX-2.3's distilled 1.1 refresh** (`NFKMLXLTX2Variant.ltx23Distilled11`, registry `ltx-2.3-distilled-1.1`;
  `Lightricks/LTX-2.3` @c1521179, LTX-2 Community License). The shipped `ltx-2.3` reads the dev transformer
  (`diffusers/LTX-2.3-Diffusers` equals `ltx-2.3-22b-dev` tensor for tensor); against dev, every distilled 1.1
  component but the transformer is byte-identical. The variant reads `ltx-2.3-22b-distilled-1.1.safetensors`, one
  file of 5947 tensors in Lightricks' own names, for the transformer alone: `model.diffusion_model.<name>` renamed
  as diffusers renames a Lightricks LoRA (`NFKMLXLTX2TransformerNet.singleFileModuleKey`, the renames of
  `NFKMLXLTX2LoRA.modulePath`). That gives the dev transformer's 4186 tensors at their shapes, and the file's 258
  embeddings-connector tensors, its autoencoders, vocoder, and text projection are left to `diffusers/LTX-2.3-Diffusers`'s
  own folders (`testTheDistilled11TransformerMatchesTheLoader`, over the released headers). The configuration is
  the dev release's `transformer/config.json`. It samples `DISTILLED_SIGMAS` unguided, as ltx-pipelines'
  `DistilledPipeline` does; the file's `model_version` is 2.3.0, below the 2.5 at which ltx-pipelines switches a
  distilled checkpoint to its ancestral sampler, so the steps are plain Euler. The single file streams and packs
  as `transformer/` does, and `measure.py` counts the file's transformer tensors alone (`READ_TENSORS`).
  A download fetches the diffusers release's components with `transformer/config.json` alone, and from
  `Lightricks/LTX-2.3` the transformer and the spatial ×2 1.1 and temporal ×2 1.0 upscalers.
  - **The upscalers** are single files whose geometry is a `config` JSON in the safetensors metadata (ltx-core's
    `LatentUpsampler`: `spatial_scale` and `rational_resampler` where diffusers' configuration says
    `rational_spatial_scale` and `use_rational_resampler`), read by `NFKMLXLTX2LatentUpsamplers.load(fileURL:)`
    under the diffusers module names, which they share. The spatial ×2 1.1 is the pixel-shuffle arrangement, the
    ×1.5 1.0 the rational resampler (`upsampler.conv` and the computed blur kernel), and the temporal ×2 1.0 the
    temporal arrangement at a width of 512. A release directory without `latent_upsampler/` or
    `temporal_latent_upsampler/` reads the ×2 1.1 and the temporal 1.0 files from its root (or from the
    single files' download), so `refinesUpsampled` and `upsamplesTemporally` run on LTX-2.3 too; the ×1.5 loads
    through `load(fileURL:)`. The two-stage recipe itself is LTX-2.5's (the record `ltx2_two_stage` holds it to
    diffusers), ltx-pipelines' `DistilledPipeline` order: stage 1 at half the size, the ×2 upsampler, stage 2 over
    `STAGE_2_DISTILLED_SIGMAS`.
  - **The distilled LoRA 1.1** (`ltx-2.3-22b-distilled-lora-384-1.1.safetensors`, 3320 tensors, no alpha tensors;
    its metadata states rank and alpha 384) adapts 1660 linear layers of the dev transformer at rank
    min(384, in, out): 1360 at 384, the 288 gate projections at 32, the 8 timestep embedders' first layers at 256,
    and the 4 patch projections at 128. Every layer's halves fit its weight (`testTheDistilledLoRA11FitsTheDevTransformer`,
    over the released header). `fuseLoRA(at:strength:)` fuses it as ltx-pipelines fuses a LoRA it loads
    (`apply_loras`): `W + (B · strength) @ A` with no alpha over rank, the delta formed in float32 (ltx-core's rule on
    Apple's GPU), the sum cast to the weight's type, before a packed load packs the transformer. Measured
    (`run_reference.py ltx23_lora_fuse`, the real LoRA's rank-384, rank-32, and rank-256 layers over seeded bfloat16
    bases at strength 0.8): every element of all three fused weights equal to ltx-core's; ltx-core's CPU rule, which
    forms the delta in bfloat16, comes to 0.9999998 against it. A streamed transformer refuses a fused LoRA, since
    its blocks are read from the release on every pass. The upscalers measured at their released weights against
    ltx-core's `LatentUpsampler` (`run_reference.py ltx23_upscalers`, a seeded latent `[1, 128, 3, 8, 12]`): ×2 1.1
    0.999999999991412, ×1.5 1.0 0.999999999963792, temporal ×2 1.0 0.9999999999915984.
  - **Released-weight parity** (`testTheDistilled11TransformerMatchesLTXCoreAtItsReleasedWeights`). The transformer is
    read from the single file with every block streamed and measured against ltx-core's own `LTXModel` over the same
    file (`run_reference.py ltx23_distilled11_real`, layerwise, at float32, bfloat16, and float64). The run is one
    distilled-sampler call over two 49-frame 192 × 256 rows with soundtracks: a text-to-video row at
    `DISTILLED_SIGMA_VALUES[5]`, and a row whose first latent frame is an image condition at timestep 0 at
    `[6]`. ltx-core's cross-modal arrangement is `gatesReadCrossSigma`. ltx-core's float64 run is the truth.
    - float32 against ltx-core's float32 (video / audio): text-to-video 0.9999999992 / 0.9999999988,
      image-conditioned 0.9999999713 / 0.9999999994. Each sits inside ltx-core's own float32-against-float64 gap,
      the order floor: 0.9999964832 / 0.9999999056 and 0.9999599371 / 0.9999999317. The 48 condition tokens at
      timestep 0 amplify order noise: the image-conditioned blocks run from 0.9999999999997 at block 0 to
      0.9999997142 at block 46 in video, and ltx-core's own float32 drifts from its float64 the same way.
    - bfloat16 against the float64 truth (video / audio): text-to-video 0.9981925885 / 0.9998568173,
      image-conditioned 0.9886910039 / 0.9999137868. Each is closer than ltx-core's own bfloat16:
      0.9908099745 / 0.9992058506 and 0.9874548515 / 0.9996192512.
    - diffusers' `LTX2VideoTransformer3DModel` over the same file (`run_reference.py ltx23_distilled11_diffusers`,
      the converter's renames plus 2.3's `prompt_adaln_single` → `prompt_adaln`, which the converter lacks) is the
      second reference. At float32 it equals ltx-core's float32 to 0.99999999994 / 0.999999999997. At bfloat16 it
      sits 0.9931088302 / 0.9997648089 from ltx-core's bfloat16: the two references round bfloat16 at different
      places. The port's bfloat16 comes to 0.9982123038 / 0.9998607082 against diffusers' float32, inside
      diffusers' own bfloat16 at 0.9945653303 / 0.9991155908. Against diffusers' bfloat16 it is
      0.9934738723 / 0.9991966691. The rounding errors of two bfloat16 runs are independent, so their gaps to
      each other add, and neither reference's bfloat16 is a target.
  - Customization: Lightricks' trainer fine-tunes any LTX-2 checkpoint it is pointed at, and
    `network(directoryURL:variant:quantizationBits:quantizationGroupSize:)` builds the distilled 1.1 transformer from
    the single file, whole or packed, for the shipped LTX-2 LoRA recipe.

  **Partial spatio-temporal guidance.** `NFKMLXLTX2Pass.perturbationMask` (`[B]`, 0 where the perturbed
  blocks apply) blends each perturbed self-attention per example, `value + mask · (attended − value)`, the
  reference's `perturbation_mask` lerp. `ltx2_stg_mask` (a batch of three, mask `[0, 1, 0]` over block 1):
  video 0.9999999999996099, audio 0.9999999999998718, the all-perturbed control 0.9999999999996109, and the
  control differs from the masked record in its attended example.

  **The duration head** (`NFKMLXLTX2DurationHeadNet`, LTX-2.5's `duration_head/`, 3.8 MB). Both connector
  streams are projected into 256, tagged by learned modality embeddings, pooled by one learned query, and an
  MLP with a tanh GELU gives a log-duration. A clip without a frame count takes the predicted length,
  clamped to `minimumSeconds`/`maximumSeconds` (1 to 20) at the frame rate and snapped to `8k + 1`
  (`NFKMLXLTX2DurationHeadNet.frames(forSeconds:…)`, Python's half-to-even rounding);
  `predictedFrameCountForPrompt:error:` answers it alone. Tiny (`ltx2_duration_head`, two queries): seconds
  0.9999999999999952 from both streams, 0.9999999999999999 video alone, 0.9999999999999922 audio alone, and
  all 60 frame counts of the reference's own `predict_num_frames` sweep equal. Released weights
  (`ltx2_real_duration_head`, float32, connector-shaped unit-RMS inputs): 3.6821983 s against 3.682198 s,
  video alone 3.6474862 against 3.6474857, audio alone 3.697795 against 3.6977944. The catalog's file rows
  for `duration_head/` and `transformer_full/` are measured at `4791a110`, the revision the variant figures
  already counted them at; `Lightricks/LTX-2.5-Diffusers` served both folders there.

  **The prompt enhancer** (`NFKMLXLTX2PromptEnhancer`, LTX-2.5's `prompt_enhancer/` with `processor/`, a
  Gemma 4 E2B read by `NFKMLXGemmaLanguage`). Off by default (`enhancesPrompts`, the request key
  `NFKMLXLTX2ParameterKey.promptEnhancement`), as the reference's `enable_prompt_enhancement` is. It renders
  the reference's system prompt (`defaultSystemPrompt`, `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT` byte for byte)
  and `user prompt: <request>` through the processor's chat template, decodes greedily for at most 600
  tokens without repeating a 5-gram, stops at tokens 1, 106, and 50, and cleans the reply as
  `clean_response` does. The release states its full-attention head width per layer (`per_layer_config`),
  which the Gemma 4 reader now reads in place of `global_head_dim`, and it stores no key or value
  projections for its 20 KV-shared layers (saved by transformers 5.15), which the loader fills with zeros
  those layers never read. A decoding step projects the last position alone (`NFKMLXGemmaNet.lastLogits`),
  as `generate` does; the projection over the whole sequence was 1 TFLOP a step. The download fetches
  neither folder (about 10 GB); the generator reads them where its directory holds them. Released weights
  against diffusers' own `enhance_prompt` (`ltx2_real_prompt_enhancer`, two requests): prompt ids exact;
  at float32, teacher-forced along the reference's reply, 178 of 178 and 223 of 223 choices equal with
  every top-five score within 2.8205e-4; at bfloat16 the greedy reply departs from the float32 one at the
  step and the token torch's own bfloat16 run departs at (step 26, gap 0.0398; step 5, gap 0.1094, past one
  bfloat16 spacing), so the bar is that measured reference floor.

  **Customization** (`NFKMLXLTX2Training.swift`), against Lightricks' trainer (`ltx-trainer` and `ltx-core`
  at Lightricks/LTX-2 e98f6d9). The trainer's model is `ltx_core`'s `LTXModel`, not diffusers'. With the
  weights renamed (`_LTX_CORE_TO_DIFFUSERS`) the two agree to 1e-7 wherever every token of a modality reads
  one timestep, and differ under first-frame conditioning or independent sigmas: `ltx_core` modulates each
  cross-modal attention's scale and shift by the modality's OWN per-token timesteps and its gate by the OTHER
  modality's sigma, which neither of diffusers' `use_cross_timestep` settings does.
  `gatesReadCrossSigma` builds that arrangement and every training prediction runs it. The trainer's
  text-to-video strategy passes no keyframe mask, so the LTX-2.5 keyframe embedding is unread in training.
  - Objective (`NFKMLXLTX2Objective`): the stretched shifted-logit-normal sampler
    (`NFKMLXLTX2SigmaSampler`), `(1 − σ)·clean + σ·noise`, the velocity target `noise − clean`, first-frame
    conditioning (clean latent, timestep zero, out of the loss), and the per-example video MSE over the
    remaining tokens plus the audio MSE, averaged. `.reference` is the shipped `t2v_lora.yaml` (`flexible`:
    each modality its own sigma, nothing conditioned); `.textToVideo` shares one sigma and conditions the
    first frame for one example in ten.
  - Oracle `ltx2_loss`: `ltx_core`'s tiny `LTXModel` in LTX-2.5's arrangement under peft's LoRA (rank 4,
    alpha 8, `to_q`/`to_k`/`to_v`/`to_out.0` of all six attentions, both matrices drawn so every gradient
    discriminates) and the trainer's own strategies, its raw draws recorded. `text_to_video` (one example
    conditioned): predictions video 0.9999999999996388 / audio 0.9999999999997439, loss 4.416752 equal,
    worst of 96 adapter-gradient cosines 0.9999991273837229. `flexible`: predictions 0.9999999999988215 /
    0.9999999999993477, loss 4.7023067 against 4.7023063, worst gradient 0.999999718595355. Sampler within
    1.79e-7 at 100 and 6000 tokens. The control, diffusers' modulation, falls to 0.9999776650 /
    0.9999950080 (`text_to_video`) and 0.9978875177 / 0.9999102389 (`flexible`).
  - Data adapter `trainingExample(video:frameRate:audio:sampleRate:prompt:)`: the video encoder
    (`NFKMLXLTX2VideoEncoderNet`, `ltx2_video_encoder`: moments 0.9999999999995969 and normalized latents
    0.9999999999995784 at 9 frames of 64², 0.9999999999995006 / 0.9999999999994873 at 17 of 64×96), the
    trainer's audio front end (`NFKMLXLTX2MelFrontEnd`: torchaudio's sinc resample within 1.79e-7 from 24 kHz
    and 3.10e-6 from 44.1 kHz, log-mel 0.9999999999997208 / 0.9999999999983908, torchaudio 2.11.0), the
    audio encoder (`NFKMLXLTX2AudioEncoderNet`, `ltx2_audio_encoder`: moments 0.999999999999441, packed
    normalized latents 0.9999999999989978), and the connectors at 1024 tokens, as the trainer stores them.
    Neither encoder is a training target: the trainer freezes both and publishes no autoencoder objective.
  - Recipe: `network(directoryURL:variant:quantizationBits:quantizationGroupSize:)` (a quantized build loads
    and quantizes one block at a time; the layers outside the blocks keep the stored type, as the trainer's
    quanto exclusions do), `fineTune` through `NFKMLXFineTune.run` (rank 32, alpha 32, AdamW 1e-4 with torch's
    defaults, gradient norm 1, `LinearLR` 1 → 0.1), `saveAdapters(of:to:)` (rank and alpha in the metadata),
    and `applyAdapters(at:)` on a generator, which re-places them on every load of the transformer stage
    and refuses a streamed transformer. A quantized base takes `NFKMLXQuantizedLoRALinear` (QLoRA), which
    cannot merge. The reference quantizes with optimum-quanto (int8 by default in its low-VRAM recipe); the
    port quantizes with MLX's affine groups, so the objective is measured over a float base. A step recomputes
    each block's activations in the backward pass (`recomputesBlocksInBackward`), as the trainer's
    `enable_gradient_checkpointing` does: each block runs through `NFKMLXCustomFunction.recomputed` over its
    LoRA arrays and its two streams, with the cotangent wait and the parameter-gradient ordering
    (`mlx-runtime-gotchas.md`, "A recomputed block's backward needs two orderings"). The transformer runs in
    its weights' type, as the trainer's bfloat16 autocast does. Recomputation leaves the loss and every
    gradient bit-identical over a float and an 8-bit base, the plain backward held equal to itself first
    (`testRecomputingBlocksInBackwardKeepsTheGradients`), and every step's loss and trained adapter over three
    steps at the full transformer's geometry with 2 blocks at 4 bits
    (`testRecomputingAtTheReleasedGeometryKeepsEveryStep`). Released (`testLTX25QLoRAStepOnReleasedWeights`,
    `transformer_full/` at 4 bits, rank 32, 49 frames at 512×320 with 1024 text tokens, 2026-11-22): build
    24.4 s to 11.31 GB, step peaks 15.86 / 17.59 / 17.58 GB under a bar of 18 GiB, 36.7–61.7 s a step, 213.9M
    trainable parameters. The same run peaked at 18.67 GB with neither ordering, and at 24.48 GB before the
    attention trained in query blocks. Without recomputation the step peaked at 84.89 GB and swapped (428 s a
    step); with it but the latents at float32, which promotes the whole stack, 42.92 GB. Tiny: the loss
    falls 4.54 → 3.86 over 60 steps; a release written to disk runs data adapter → 8-bit build → fine-tune
    → save → `applyAdapters` with the reloaded transformer's velocities equal to the trained one's.

- `NFKMLXT5Encoder` (`@objc`) — the T5 v1.1 text encoder (`T5EncoderModel`), the text conditioning for the
  LTX pipeline and a reusable building block (the same family conditions Wan / PixArt / SD3 / Flux). A
  stack of pre-normalized blocks with two T5-isms: the attention is unscaled and adds a bucketed
  **relative-position bias** (`NFKT5Attention.computeBias`, the Mesh-TensorFlow bidirectional bucketing,
  computed once from block 0's table and shared across all layers, passed as the SDPA additive mask), and
  the norm is **T5LayerNorm** — an RMS norm with a weight and no mean subtraction. The feed-forward is
  gated (`wo(gelu(wi_0(x)) · wi_1(x))`, tanh-approx GELU). Module keys mirror the reference
  (`shared`, `encoder.block.N.layer.0.SelfAttention.{q,k,v,o}`, `.layer.0.layer_norm`,
  `.layer.1.DenseReluDense.{wi_0,wi_1,wo}`, `.layer.1.layer_norm`, `encoder.final_layer_norm`), so the
  sharded release loads through `NFKMLXReleaseWeights.arrays` with no remap and no transpose (all 2-D).
  `NFKMLXT5Configuration.xxl` is T5-XXL (d_model 4096, 24 layers, 64 heads, d_ff 10240). Reference
  parity against transformers on the first numeric run (`run_reference.py ltx_t5`, the `ltx` oracle env):
  embedding seam exact, first block 0.9999999999996, full text embedding cosine 0.99999999998. ~19 GB fp32
  sharded — the memory crux of the LTX pipeline, which stages the encoders sequentially.
  At bf16 (Wan's umT5 and SD3's T5-XXL when float32 does not fit, MADLAD-7B's `half`) it rounds as
  transformers' eager path does: the norm normalizes in float32, rounds, and then scales in bf16; the
  attention rounds the scores, rounds again after adding the bias, and takes the softmax in float32
  (`NFKReferenceRounding.attention`); and `gelu_new` is eight torch operations, each rounding, with
  `pow(x, 3)` rounding `x²` before multiplying by `x` (`NFKReferenceRounding.geluNew`, the torch
  behavior measured, not read). transformers keeps `wo` float32 only for a float16 load, so at bf16 the
  residual stays bf16. `t5_layer_probe` records a released encoder block by block: umT5-XXL isolated
  worst 0.0023 of the floor, T5-XXL 0.017, every norm, attention, and activation piece exact
  (`testUMT5XXLInBFloat16…`, `testT5XXLInBFloat16…`, and their `BlockPieces` tests). The oracle reads
  each `tokenizer.json` as a fast tokenizer; Wan's `tokenizer/` ships only `spiece.model`, so its run
  takes the store's `umt5-tokenizer`.
  FLUX.1 [schnell]'s T5-XXL (`text_encoder_2/`, stored bf16) has its own pair, `flux_t5_xxl_bf16` /
  `flux_t5_xxl_f32` (`testFluxT5XXLInBFloat16…` and `testFluxT5XXLBlockPieces…`, `IK_VAL_FLUX_SCHNELL_FULL`),
  taken with `IK_PROBE_TOKENIZER` at the release's `tokenizer_2/`, since its sibling `tokenizer/` is CLIP's:
  isolated worst 0.017 of the floor (block 0), and the final norm 1.007 times the floor from float32
  (2.283e-04 against the reference's 2.269e-04).
  **Streaming (2026-12-07).** `NFKMLXT5EncoderNet` streams its blocks through `NFKMLXLayerStream`
  (`layerStream`, `verifyStream()`, `NFKMLXT5Encoder.loadWeights(into:from:precision:dtype:streamed:)`). A plain T5
  holds block 0, whose table gives every block its bias, and refuses a plan that streams it. umT5 streams any
  block, and a streamed block computes its own bias after its read. `NFKMLXT5Encoder.footprint(directory:dtype:)`
  lists blocks 1 on as the repeated layers (layer `i` is block `i + 1`) and counts block 0, the embedding, and
  the final norm as held; it skips transformers' `encoder.embed_tokens` copy of the embedding.
  `streamedBlocks(_:stage:footprint:)` turns a plan into block numbers. The stream sets
  `NFKMLXLayerStream.readsAheadAcrossPasses` false: each encoding primes its first streamed block, and the last
  streamed block reads none after it, so between encodings the encoder holds no streamed block and the next
  stage of a staged pipeline loads beside nothing the encoder read. Streamed and held encodings agree bit for
  bit at float32 and bf16, masked and unmasked, and a failed read throws once (`NFKMLXT5StreamingTests`).
  FLUX.1 streams T5-XXL (the FLUX.1 entry's "T5-XXL streaming"); SD3, LTX-Video, and Wan hold it whole. On
  FLUX.1 [schnell]'s T5-XXL at float32, blocks 16 to 23 streamed, on a short prompt
  (`testTheSchnellT5XXLEncodesItsHeldValuesStreamedOnReleasedWeights`): max difference from held 0, 3,087,138,816
  bytes per pass, the encoding 2.94 s streamed and 5.38 s held. The held encoding runs first, and its time
  includes its lazy weight reads.
- `NFKMLXFlowMatchScheduler` — the rectified-flow sampler (`FlowMatchEulerDiscreteScheduler`), the sampler
  LTX / Flux / SD3 / Wan / Z-Image use, a value type with no parameters. The schedule is a sigma ramp from
  1 to 0 with **dynamic resolution-dependent shifting** (a per-sequence-length `mu = base_shift + slope·
  (seq − base_seq)` warps the ramp: `σ ← exp(mu)/(exp(mu) + 1/σ − 1)`) and a **terminal stretch** so the
  last non-zero sigma lands on `shiftTerminal` (0.1). A step is one Euler update `x + (σ_next − σ)·v`.
  **Verified against diffusers** (schedule exact: sigmas to 1e-4, terminal sigma 0.1) under `swift test`
  (pure Float math, no MLX eval).
- `NFKMLXLTXPipeline` — the LTX-Video text-to-video pipeline glue, chaining the three parity-verified
  stages: T5 encode → the DiT denoised over the flow schedule with classifier-free guidance → the VAE
  decode. With the DiT's patch size of 1 the latent packing to/from the token sequence is a single reshape
  of the VAE's NDHWC latent. The stages are held together for a run but a caller manages residency (the
  19 GB T5, the 7.7 GB DiT, and the VAE do not all fit resident on 32 GB, so they load and free in turn,
  the Music 3 pattern). Validated by a weight-free glue test on matching tiny configurations (the packing,
  the guided loop, unpacking, and decode produce a correct-shaped clip) plus the four stages' own parity —
  a sampled clip cannot be compared bitwise, as with Music 3. The VAE + DiT + T5 + flow are the complete
  LTX text-to-video path. `pipeline(directoryURL:)` reads `transformer/` and `vae/` through the public
  `NFKMLXLTXTransformer` / `NFKMLXLTXVideoVAE` readers and loaders the generator uses, and a test holds a
  saved directory to the stages it came from.
- `NFKMLXZImageTransformerNet` — the Z-Image S3-DiT (`ZImageTransformer2DModel`, Alibaba Tongyi), the
  denoising transformer of a 6B text-to-image model and the third DiT family beside the SD UNet and LTX.
  **Single-stream**: the image latent tokens and the caption tokens are concatenated and every layer's
  self-attention runs over the join, rather than a separate cross-attention branch. Three stages: a
  `noise_refiner` (2 modulated blocks over the image tokens alone), a `context_refiner` (2 UN-modulated
  blocks over the caption tokens alone), then 30 unified `layers` over the concatenation. The block is a
  Sandwich: `attention_norm1` before and `attention_norm2` after the attention, the same for the FFN,
  with a 4-chunk adaptive modulation (scale/gate for each of attention and FFN, gates `tanh`'d, scales
  `1 +`). SwiGLU FFN (hidden `dim/3·8` = 10240), per-head RMS q/k norm, and a **3-axis complex rotary**
  (`view_as_complex`, axes `[32,48,48]` summing to headDim 128, θ 256) over the (frame, height, width)
  grid. The caption is a Qwen3-4B embedding (`cap_feat_dim` 2560) projected in through
  `RMSNorm → Linear`; base text-to-image feeds only the latent + caption (the SigLIP visual-semantic
  tokens are the edit variant's input). Sequence lengths pad to a multiple of 32 with learned
  `x_pad_token`/`cap_pad_token` at (0,0,0) positions. Module keys mirror the reference exactly (73
  at the tiny config, `all_x_embedder.2-1`/`all_final_layer.2-1` ModuleDict keys included), so a release
  loads with no remap and no transpose (every weight ≤ 2-D). For parity the caption features are
  supplied directly (no Qwen3), so the DiT is validated in isolation, as the LTX DiT is. Reference
  parity against diffusers on the first numeric run (`run_reference.py z_image`, tiny random config,
  the `ltx` oracle env — diffusers 0.36 carries ZImageTransformer2DModel): the t_embedder seam exact and
  the full velocity cosine **0.9999999999999653**, with the pad-token path exercised (sequence lengths
  not a multiple of 32).
  The Flux VAE Z-Image encodes into is the shared `NFKMLXSDAutoencoder`: its `vae/config.json` is a
  diffusers `AutoencoderKL` (16 latent channels, `[128,256,512,512]`, `mid_block_add_attention`) that
  differs from Stable Diffusion's only in dropping the quant convolutions (`use_quant_conv: false`,
  `use_post_quant_conv: false`) and in a centering `shift_factor` 0.1159 / `scaling_factor` 0.3611. So
  `NFKMLXSDVAEConfiguration` gained `useQuantConv` (the two 1×1 convs are now optional `Conv2d?` — when
  absent the encoder's `conv_out` is the moments directly and decode reads the latent directly) and
  `shiftFactor`, and `.flux` is the preset. Reference parity against diffusers' AutoencoderKL at a
  tiny `use_quant_conv=False` config (`run_reference.py flux_vae`, `ltx` env): encoded-mean cosine
  0.9999998591898961, decode cosine 0.9999999948059418.
  `NFKMLXZImagePipeline` chains it end to end (S3-DiT denoised over the flow schedule with
  classifier-free guidance → Flux VAE decode). The caller supplies the caption embedding (the Qwen3-4B
  hidden states), as the SD pipeline takes a text context — Z-Image's text step is the shipped Qwen3
  decoder (already at reference parity), read for its penultimate hidden state (`hidden_states[-2]`, which
  is `NFKMLXLanguageNet.layerStates(tokens)[count − 2]` — the existing per-layer seam) after the Qwen chat
  template, run and freed separately. So no new port is needed for the text step; Qwen3 + the seam cover
  it. `NFKMLXFlowMatchConfiguration.zImage`
  is its schedule (a smaller resolution shift, no terminal stretch, `sigma_min` 0); the DiT timestep is
  `1 − σ` and the flow velocity is negated before the Euler step, both the reference's conventions.
  Validated by a weight-free tiny-config glue test (the guided loop, the timestep/latent conventions,
  the centered-latent decode) plus the DiT/VAE/flow parities — a sampled image is not bitwise-comparable,
  as with LTX and Music 3. The Qwen3-4B DiT + Flux VAE + flow are the complete Z-Image text-to-image path.
  `generate(image:strength:…)` is the image-to-image (edit) path — the Flux VAE encodes the source, a
  latent is drawn from the encoded distribution (`NFKMLXSDAutoencoder.latentSample`, diffusers'
  `DiagonalGaussianDistribution.sample`, its noise the first draw after the seed), the latent is noised to
  `strength` through the scheduler's flow `addNoise`, and the denoise runs from the
  matching step, diffusers' own `pipeline_z_image_img2img`. The paper's SigLIP-conditioned editing is a
  separate original-repo model not present in the diffusers Z-Image (its transformer takes only the image
  latent and the caption; neither diffusers pipeline references SigLIP), so there is no reference to port
  it against — the img2img path here is diffusers' actual edit capability. The FLUX ControlNet draws its
  control latent the same way before the initial noise, as diffusers' `FluxControlNetPipeline` does. The SD3
  ControlNet draws it after the initial noise: diffusers samples it from torch's global generator, outside
  the seeded one.
- `NFKMLXSANATransformerNet` — the SANA linear-attention DiT (`SanaTransformer2DModel`, NVIDIA), the
  fourth DiT family. Two things set it apart: the self-attention is **linear** — ReLU feature maps,
  `O = ((V·1̂) @ ReLU(K)) @ ReLU(Q)` normalized by the ones row, O(N) rather than O(N²), which is what
  lets it run at high resolution — and the feed-forward is a **GLUMBConv** (an inverted-bottleneck gated
  Depthwise convolution over the 2-D token grid: `conv_inverted` 1×1 to `2·hidden`, SiLU, `conv_depth`
  3×3 depthwise, gate-split `x · silu(gate)`, `conv_point` 1×1, no bias), not a pointwise MLP. Each
  block also cross-attends to the Gemma text embedding through ordinary softmax attention (heads 20,
  head_dim 112). Conditioning is PixArt-α `AdaLayerNormSingle`: one shared timestep embedding plus a
  per-block learned `scale_shift_table` [6, inner], expanded to the six modulation parameters; the output
  norm reads the pre-linear embedded timestep against a top-level `scale_shift_table` [2, inner]. Patch
  embed is a stride-`patch` `Conv2d` (no positional embedding). The caption enters through
  `PixArtAlphaTextProjection` (Linear → GELU-tanh → Linear) and an RMS `caption_norm`. Module keys mirror
  the reference (54 at tiny); the convolution weights load transposed to MLX's NHWC. Reference parity
  against diffusers on the first numeric run (`run_reference.py sana`, tiny random config, `ltx` env):
  embedded-timestep seam exact, full velocity cosine **0.9999999999999959**.
  `NFKMLXDCAutoencoderNet` is SANA's Deep-Compression Autoencoder (`AutoencoderDC`), which compresses
  an image 32× spatially (against a Stable Diffusion VAE's 8×) — that is what keeps SANA's latent-token
  count low enough to run at high resolution. It is deterministic (`encode` returns one latent, not a
  Gaussian), built from two block families: `ResBlock`s at the shallow stages and `EfficientViTBlock`s
  (a multiscale ReLU linear attention — grouped multiscale-kernel q/k/v projections, then the same
  `O = ((V·1̂) @ ReLU(K)) @ ReLU(Q)` linear attention the DiT uses — plus a GLUMBConv with an RMS norm and
  a residual) at the deep stages. Down/up sampling is pixel-unshuffle / pixel-shuffle with a
  channel-averaging (`DCDownBlock`) or channel-repeating (`DCUpBlock`) shortcut; the released SANA uses a
  stride-2 Conv downsample and a nearest-interpolate upsample. The `pixelUnshuffle` / `NFKMLXPixelShuffle`
  helpers are shared with Real-ESRGAN / BiSeNet. The reference's `<blocks>.<i>.<j>` `nn.Sequential`
  indices map onto the module's `<i>.block.<j>` (a stage is an `NFKDCStage` holding a `[Module]`); the
  convolution weights load transposed to NHWC. Reference parity against diffusers' AutoencoderDC on
  the first numeric run (`run_reference.py dc_ae`, tiny random config, `ltx` env): latent cosine
  0.9999999999999344, decode cosine 0.9999999999999848. Also validated on the actual released SANA
  weights end to end (`NFKMLXDCAutoencoderNet.loadWeights` reads the diffusers checkpoint, remapping the
  `<blocks>.<i>.<j>` Sequential indices to `<i>.block.<j>` and transposing the convs): on the real 1.2 GB
  `Sana_600M` VAE over a 256×256 image at the full 32× compression, latent cosine 0.9999999999918, decode
  cosine 0.9999999998 (`run_reference.py dc_ae_real`, `IK_VAL_DCAE`) — the released config, the real
  checkpoint, and the loader confirmed, not just the tiny-config architecture.
  `NFKMLXSANAPipeline` chains it end to end (linear-attention DiT denoised over the flow schedule with
  classifier-free guidance → DC-AE decode). The caller supplies the caption embedding (the Gemma text
  encoder's last hidden state), as the SD pipeline takes a text context. The sampler is SANA's released
  `DPMSolverMultistepScheduler` (`NFKMLXDPMSolverScheduler`, at reference parity — see the scheduler
  entry below), not a stand-in. Validated by a weight-free tiny-config glue test plus the DiT/VAE
  parities. SANA's text encoder is `NFKMLXGemma2Net` (Gemma-2, ported here — see the Gemma-2 entry):
  the caller runs it for the caption features. The SANA text-to-image path is complete.
  `NFKMLXSANAPipeline.pipeline(directoryURL:)` reads a diffusers release: the DiT from `transformer/`
  through `NFKMLXSANATransformerNet.configuration(fromHuggingFace:)` and `loadWeights(into:fromDirectory:)`
  (diffusers' own names, the patch convolution transposed), the DC-AE from `vae/` at `.sana`. The reader
  refuses `guidance_embeds`, a `qk_norm`, and an `interpolation_scale`, which this DiT does not carry. The
  released 600M transformer (`IK_VAL_SANA`) is held to diffusers by `run_reference.py sana_release`
  (`IK_PARITY_SANA_RELEASE`), the loader included.
  Customization of the DiT: `NFKMLXSANAGenerator.fineTune` (`NFKMLXSANATraining.swift`), the step of NVlabs'
  `train_scripts/train_dreambooth_lora_sana.py` at `edd85c3`, whose step is diffusers' script's. LoRA rank 4, alpha 4,
  Gaussian-initialized, on `to_q`, `to_k`, and `to_v` of both attentions; AdamW at 1e-4, decay 1e-4, norm clipped to 1.
  - The trainer builds `FlowMatchEulerDiscreteScheduler` from the release's DPM-Solver settings. Their shift is under
    `flow_shift`, which that scheduler does not read, so training runs at shift 1 and sampling at 3. The recipe keeps the
    trainer's 1 and takes `shift:`.
  - The trainer pads captions to 300 tokens under a mask. The DiT here reads one example at a time, so each caption keeps
    its own length and a batch may mix sizes. The oracle runs the padded batch.
  - The trainer encodes captions without the complex human instruction, which the pipeline and the generator add by default.
  - Prior preservation is left out: it doubles each batch with class pictures the base model makes, which a caller can add
    as examples of its own.
  - `run_reference.py sana_lora_loss` (`IK_PARITY_SANA_LORA_LOSS`, `flux3` env, the trainer's path in `IK_SANA_TRAINER`)
    records the table, the draws, the loss, every gradient, three clipped updates, and the saved file.
  - The released 600M transformer at 1024 pixels takes 1.3 s a step on an M1 Max and peaks at 3.8 GB. Sixteen steps at
    1e-3 on one picture bring its held-out loss from 0.691 to 0.553.
  Customization of the DC-AE: untrainable here. mit-han-lab/efficientvit trains the diffusion model over
  precomputed latents, and dc-ai-projects/DC-Gen's autoencoder trainer calls `forward_train`, which no
  published model implements. The ruling rests on that gap: a later DC-Gen commit that implements
  `forward_train` reopens it.
- `NFKMLXWanTransformerNet` — the Wan text-to-video DiT (`WanTransformer3DModel`, Alibaba Wan), the fifth
  DiT family. A 3-D sequence transformer over a `Conv3d`-patchified video latent (patch `(1,2,2)`), with
  the same 3-axis interleaved rotary as Z-Image (`NFKZImageRope` reused, θ 10000, axes `t = headDim −
  2·h`, `h = w = 2·(headDim/6)`) over the (frame, height, width) grid. Each block runs self-attention
  (with rotary), cross-attention to the text embedding, and a gelu-approximate feed-forward
  (`ffn.net.0.proj`/`net.2`), under PixArt-α adaptive norms — a shared `time_proj` [6·inner] plus a
  per-block `scale_shift_table` [1,6,inner]; the cross-attention norm (`norm2`) is an affine LayerNorm
  applied UN-modulated, where `norm1`/`norm3` are non-affine and modulated. The q/k norm is
  `rms_norm_across_heads` — an RMS norm over the whole inner width before the head split, where
  Z-Image norms per head. The condition embedder is `time_embedder` (TimestepEmbedding) → `time_proj`,
  plus `text_embedder` (`PixArtAlphaTextProjection`). This is the text-to-video path (no
  image-conditioning branch, no `added_kv`). Module keys mirror the reference (69 at tiny); the 5-D
  `Conv3d` weight loads transposed to NDHWC. Reference parity against diffusers on the first numeric
  run (`run_reference.py wan`, tiny random config, `ltx` env): full velocity cosine
  **0.9999999999999767**. The released weights at bf16 have their own check,
  `testWan21TransformerInBFloat16MatchesTheBFloat16Reference` (`run_reference.py wan_release_probe`,
  records `wan21_t2v_1_3b_cut2_bf16` / `_f32`, `ltx` env). It holds the Wan 2.1 T2V 1.3B transformer, cut
  to its first two blocks, to diffusers' bf16 run of the same weights and to that run's float32 floor.
  Both sides load as `from_pretrained(torch_dtype=bfloat16)` does: the `_keep_in_fp32_modules` parameters
  (`time_embedder`, every `scale_shift_table`, `norm2`; `NFKMLXWanRelease.keepsFloat32`) stay float32 as
  stored, and every other tensor converts to bf16. Measured: the worst seam on the reference's input
  (`blocks.0`) sits at 0.18 of its floor, and the velocity at 2.550e-05 from float32 against the
  reference's own 2.433e-05. The Wan 2.1 entries offer the cast through `NFKModelLoadOptionPrecision`
  `bfloat16`, which governs the `transformer` stage alone; the text encoder and the VAE load as their plan
  gives them, and the memory estimate holds the VAE at float32 within that stage.
  `NFKMLXWanVideoVAENet` is the Wan 3D causal VAE (`AutoencoderKLWan`, the Wan 2.2 residual path),
  the last stage of the Wan pipeline and the hardest port of this batch. It also serves Qwen-Image 2.1
  under `NFKMLXWanVAEConfiguration.imageOnly`, which collapses every temporal kernel, pad, and stride
  to one; the flag defaults off and Wan's own measured path is unchanged by it. It compresses a video 4× in
  time and 16× in space. Unlike the LTX VAE (a clean full-clip causal forward), it runs a stateful
  streaming loop: the encoder consumes frames in chunks (1, then 4 at a time) and the decoder emits one
  latent frame at a time, threading a per-convolution feature cache (`feat_cache`) that supplies each
  causal convolution's temporal context across chunk boundaries — the temporal up/downsampling happens
  Only on that cache path, so a one-shot forward would skip it. `NFKWanCache` holds the per-conv slots
  (persisting across chunks, the index reset per chunk) with the reference's `Rep` / `frames` / `empty`
  states; `wanCausal` runs the caching dance (borrow the previous chunk's last frame when a chunk has
  fewer than two). `NFKWanCausalConv3d` holds its `weight`/`bias` directly (the reference is an
  `nn.Conv3d` subclass) via the functional `conv3d`, zero-padding the time axis on the left only. The
  residual down/up blocks carry the cacheless `AvgDown3D` / `DupUp3D` reshape shortcuts; the temporal
  resample `time_conv` doubles the frame count by splitting its doubled channel and interleaving it as a
  new frame sub-axis. Reference parity against diffusers' AutoencoderKLWan at a tiny residual config
  on a 5-frame clip (`run_reference.py wan_vae`, `ltx` env): encoder moments cosine 0.9999999999999997,
  decode cosine 0.999999999999892. The one load-bearing trap was the patchify channel order: the
  reference packs the `patch²` spatial block into the channel as `(C, pw, ph)`, not `(C, ph, pw)` — the
  swapped order left the encoder at 0.998 and the decode at 0.26 (the per-stage seams were exact through
  the last up-block, which pinned the fault to the final unpatchify and, symmetrically, the conv_in
  patchify). The RMS `gamma` loads flattened from its `[C,1,1,1]` layout; the 5-D/4-D conv weights
  transpose to NDHWC/NHWC. The non-residual Wan 2.1 path is implemented too (`isResidual` config,
  `.wan21` / `.tiny21`): Wan 2.1 replaces the residual down/up blocks (AvgDown3D / DupUp3D shortcuts) with
  a flat down-block list and a halving upsampler (`NFKWanUpBlock`, whose `WanResample` defaults
  `upsample_out_dim` to `dim/2`, so an inner decoder stage's input is halved), drops the patchify, and
  uses 16 latent channels. The encoder/decoder branch on `isResidual` and hold the blocks as `[Module]`
  with a type-dispatched forward. Reference parity against diffusers' AutoencoderKLWan at a tiny
  non-residual config (`run_reference.py wan_vae_21`): latent cosine 0.9999999999999978, decode
  0.9999999999999261, with the 2.2 residual path still at parity.
  `NFKMLXWanPipeline` chains it end to end (DiT denoised over the flow schedule with classifier-free
  guidance → the 3D VAE decode, over the `[C,F,H,W]`↔`[1,F,H,W,C]` bridge and the release's per-channel
  latent mean/std). The caller supplies the umT5 text embedding (a T5-family encoder).
  `pipeline(directoryURL:)` reads `transformer/`, `vae/`, and the scheduler's flow shift through the
  public `configuration(fromHuggingFace:)` and `loadWeights(into:fromDirectory:precision:)` on each stage,
  the readers `NFKMLXWanVideoGenerator` uses. The sampler is
  Wan's released `UniPCMultistepScheduler` (`NFKMLXUniPCScheduler`, at reference parity — see the
  scheduler entry below), not a stand-in. Validated by a weight-free tiny-config glue test plus the
  DiT/VAE parities. Wan's text encoder is umT5, now verified: `NFKMLXT5Encoder` gained a
  `perLayerBias` configuration (`.umt5XXL` / `.tinyUMT5`) — umT5 (`UMT5EncoderModel`) differs from plain
  T5 only in giving every layer its own relative-position bias (plain T5 shares block 0's across the
  stack); everything else (T5LayerNorm, the gated FFN, the unscaled attention) is the same code.
  Reference parity against transformers' UMT5EncoderModel at a tiny configuration (`run_reference.py
  umt5`, the `llm` env): text embedding cosine 0.9999999999999984, with the plain-T5 shared-bias path
  still at parity. The Wan text-to-video path is complete.
  Customization of the Wan VAE: untrainable here. Wan-Video/Wan2.1 (`wan/modules/vae.py`) and Wan2.2
  (`wan/modules/vae2_2.py`) define the network with no objective and no training script.
- Wan 2.2 T2V-A14B and I2V-A14B (`NFKMLXWanVideoGenerator`, `wan2.2-t2v-a14b` / `wan2.2-i2v-a14b`,
  `Wan-AI/Wan2.2-T2V-A14B-Diffusers` @5be7df9 and `Wan-AI/Wan2.2-I2V-A14B-Diffusers` @596658f, Apache-2.0)
  — two `WanTransformer3DModel` experts at the 14B geometry (40 × 128 heads, 40 blocks), each 57 GB at
  float32, with umT5-XXL and the Wan 2.1 autoencoder. Reference: diffusers 0.40 `WanPipeline` and
  `WanImageToVideoPipeline` with `transformer_2` and `boundary_ratio`.
  - A step whose timestep is at least `boundary_ratio · 1000` (875 for T2V, 900 for I2V) runs on
    `transformer/` at `guidance_scale`, a later one on `transformer_2/` at `guidance_scale_2`
    (`lowNoiseGuidance`, defaulting to the first). Guidance applies on both only where `guidance_scale`
    is above 1. `NFKWanDenoiser` holds the latent and the UniPC history between steps, so the generator
    loads the low-noise expert when the schedule reaches it.
  - I2V-A14B reads 36 channels (noise, a 4-channel mask, 16 latent channels) and predicts 16
    (`NFKMLXWanConfiguration.outChannels`); it has no image encoder (`image_dim` null). The condition is
    the autoencoder's mean of `[image, zeros…]` (or `[image, zeros…, last image]`), standardized; the mask
    repeats pixel frame 0 four times and is `[4, F', H', W']`. The image is resized to the clip's size by
    PIL's 8-bit Lanczos (`VaeImageProcessor`'s `resample="lanczos"`), added to `NFKMLXPILResample`.
  - Each expert is a stage of its own after the autoencoder's (`[text, vae, high, low]`); packed
    (`quantizationBits` 2 to 8, block by block from the float32 store, `NFKMLXWanBlockedLoad`, shared with
    Animate) or streamed per block where the plan cannot hold it. A packed or streamed expert merges a LoRA
    only as it loads, so `addAdapter(at:scale:expert:)` releases a loaded one.
  - Measured on test-dev releases (`Tools/wan22-a14b-testdev/make_testdev.py`: the release's configs with
    2 heads × 24, 2 blocks, ffn 96, text 32, umT5 2 layers at the 256,384 vocabulary, VAE base 8; the two
    experts on different seeds), `run_reference.py wan22_a14b_pipeline` (wananimate env), 9 frames of
    32 × 48, six steps, guidance 4 and 3: the reference runs steps 0 to 1 on the high-noise expert in both
    releases. T2V final latents 1.0000000, clip 1.0000000; I2V Lanczos resize byte-exact, condition
    0.99999992, final latents 0.99999998 (1.0000000 with a last frame), clip 1.0000000. A streamed block
    and a staged expert compute exactly as held ones; an 8-bit pack holds the latents above 0.999.
  - The first measurement read 0.99994. Per-step records (`step.<i>`, `call.<k>`) put it on the
    low-noise expert's first step (one forward at 0.999), and the expert matched at a timestep one unit
    higher: diffusers 0.40 builds UniPC's flow sigmas differently from 0.36 (see
    `NFKMLXUniPCScheduler`), which the port now follows. The Wan 2.1 pipeline and UniPC records were
    regenerated under diffusers 0.40.
  - Released experts held by shape: `wan22-{t2v,i2v}-a14b-transformer{,-2}` (`IK_SHAPES_ROOT`). No
    released-weight run: a release is 126 GB.
  - Request defaults (2026-12-08) are the releases' own: 40 steps; T2V guidance 4 with the low-noise
    expert at 3, I2V guidance 3.5 on both, as Wan 2.2's `t2v-A14B` and `i2v-A14B` configs sample. I2V with
    neither side named takes the first frame's shape at 832 × 480's area on the 16-pixel grid, as the
    diffusers model card computes it (`aspectSize`).
- `NFKMLXWanLoRA` — released Wan adapters merged into `NFKMLXWanTransformerNet` or `NFKMLXWanAnimateNet`,
  measured against diffusers' `WanLoraLoaderMixin.lora_state_dict` → `load_lora_into_transformer` →
  `fuse_lora` (`run_reference.py wan_lora`, the `ltxtrain` env, which carries PEFT). Three layouts:
  - PEFT (`transformer.<path>.lora_A` / `.lora_B`, optional `.lora_B.bias`). Without the file's
    `lora_adapter_metadata` the scaling is 1 (`alpha == rank`); with it (keys under `transformer.`, the
    prefix diffusers saves them under and the only ones it reads back), `lora_alpha / r`, the
    `rank_pattern` / `alpha_pattern` keys matched against the path's end, `alpha / √r` under rsLoRA.
  - Original Wan (`diffusion_model.<name>`, `lora_down` / `lora_up` + `.alpha`, or `lora_A` / `lora_B`
    without one; `.diff_b` bias deltas). The reference folds `alpha / rank` into the down and up weights
    in the FILE's precision, the factor split so the up weight takes a power of two, before the fuse;
    the merge rounds the same way, which matters for the bfloat16 files most releases publish. The
    head's `.diff` is a full weight delta (the reference spells it as `lora_A` against an identity
    `lora_B`). The reference drops the normalizations' `.diff` (stored as zeros), every other block
    `.diff`, and a `time_projection` bias delta that arrives without its weights (AccVideo); the merge
    drops the same keys and reports them. The reference reads an `.alpha` on the blocks' layers alone and
    refuses a file that states one on the head, the embedders, or the time projection; so does the merge.
  - musubi-tuner (`lora_unet_blocks_<n>_<layer>`, alpha required), attention and feed-forward only.
  PEFT copies the file's tensors into adapter parameters of the BASE layer's type, so only the alpha fold
  rounds at the file's precision: the delta is `up · down · scaling` in float32, added to the weight at the
  weight's own type, and a bias delta likewise. Two adapters fuse one after the other. diffusers'
  `fuse_lora(lora_scale:)` scales only the adapter loaded last and fuses any earlier one at 1 (measured:
  the stacked case's first adapter matches its own scaling to 1.5e-8 and misses the scaled one by 8.5e-3);
  the port takes a scale per adapter (`addAdapter(at:scale:)`), and the measured stacked case merges the
  first at 1 to hold the reference.
  A DoRA file is refused: the reference silently drops `dora_scale` and loads the rest as a plain LoRA.
  diffusers maps the original and musubi layouts onto the text-to-video names only (`attn1`,
  `ffn.net.0.proj`), so it cannot load them into its Animate transformer, whose modules keep the
  original names; the port reads them onto Animate's modules directly, and the measured case holds that
  merge to the fuse of the same adapter in PEFT form. Every target is checked before any weight changes.
  The generators take adapters through `addAdapter(at:scale:)` (`addAdapterAtURL:scale:error:`),
  merged on every load of the transformer, into a packed Animate transformer before each block packs. A
  streamed Animate transformer takes none. Measured: every merged weight and bias equals diffusers'
  fuse exactly (largest gap 0.0) in all eight cases: the original layout with alphas at bfloat16, the
  original layout with the head's `.diff`, musubi, PEFT without and with metadata, two stacked adapters,
  Animate in PEFT form, and Animate in the original layout held to its PEFT twin.
- Wan LoRA fine-tuning (`NFKMLXWanVideoGenerator.fineTune`, `NFKMLXWanTraining.swift`) — Wan-Video and
  diffusers publish no Wan training code, so three community trainers are the references, each a preset
  (`NFKMLXWanTrainingPreset`). All three noise `(1 − σ)·clean + σ·noise`, hold the prediction to
  `noise − clean`, and average the squared error in float32. They differ in:
  - finetrainers (684c0db): `u` logit-normal (0, 1), the index `⌊1000u⌋` into diffusers' unshifted table
    `(1000 − i)/1000`, the timestep `⌊1000σ⌋` (so 0.999 reads 998); the clean latent a posterior sample
    of the normalized moments; the prompt encoded padded with no mask, padded outputs kept; LoRA on the
    attention projections; AdamW 5e-5, betas (0.9, 0.99), weight decay 1e-4, warm-up from 0, clip 1.
  - DiffSynth-Studio (1e8ae1d): an index uniform over the shift-5 table `5s/(1 + 4s)` on torch's
    `linspace(1, 0, 1001)[:-1]`, the timestep cast to the pipeline's type and σ and the loss weight read at
    the nearest table entry; the weight a Gaussian over the timestep, shifted to a minimum of 0 and scaled
    to a mean of 1; the posterior mean; LoRA on the attention and feed-forward projections; AdamW 1e-4,
    weight decay 0.01, warm-up `(step + 1)/5`, no clip. Its saved file carries the original names with
    PEFT's `.default` level and no alpha; its loader fuses at 1, so the save folds the scaling into the up
    weight. Its trainer exposes no alpha option (alpha equals rank).
  - musubi-tuner (f8a1b03): `shift` sampling at 3.0, `t = shift(sigmoid(n))` and the timestep `1000t + 1`;
    the posterior mean; LoRA on every block linear layer at alpha 1; AdamW 2e-4, clip 1. Its default
    `sigma` mode (an index into the unshifted table) is `musubiTable`.
  Two torch details the samplers hold: torch's CPU float32 `linspace` fills the first half from `start` and
  the second from `end`, each entry one fused multiply-add (an unfused product and sum miss 82 of the
  1001 entries); DiffSynth's loss-weight table needs torch's `exp` (Sleef) and its float32 sum order to
  come out exact. musubi's `flash_attention` rounds a float32 query, key, and value to bfloat16 before
  torch's attention, so its record proper attends in float32 and keeps musubi's own run beside it.
  Measured (`run_reference.py wan_lora_finetrainers` / `wan_lora_diffsynth` / `wan_lora_musubi`, one tiny
  random transformer per trainer under the trainer's own LoRA code, rank 4, alpha 8): every recorded draw
  equal (musubi's shift timesteps within 6.1e-5, one float32 unit near 1000; DiffSynth's whole table and
  its weights exact); predictions 0.99999998 / 0.99999990 / 0.99999993 (0.99999978 against musubi's own
  bfloat16 attention); losses 3.1826549 against 3.1826553, 0.14676003 against 0.14675987, 2.4950247
  against 2.495024; lowest adapter gradient cosine 0.99999984 / 0.99999983 / 0.99999982; each trainer's
  saved file written by `saveAdapters` key for key, and merged back through `NFKMLXWanLoRA` equal to the
  trainer's own fuse (gap 0.0) or its adapted model (cosine 1.0).
  Wan 2.2 A14B experts: DiffSynth-Studio trains each expert of T2V-A14B and I2V-A14B as a LoRA of its own,
  drawing the index from the expert's side of the boundary (`--max_timestep_boundary` /
  `--min_timestep_boundary`: 0.417 for T2V, timestep 875 on the shift-5 table; 0.358 for I2V, timestep
  900). `NFKMLXWanTrainingPreset.diffSynth(expert:imageToVideo:)` sets that range; the bounds are float64
  so `⌊1000 · 0.417⌋` is 417, as Python computes it. `network(directoryURL:expert:quantizationBits:)` builds
  `transformer/` or `transformer_2/`, packed for QLoRA where asked. An I2V expert's example carries the
  condition built from the clip's own first frame (DiffSynth's `WanVideoUnit_ImageEmbedderVAE`, the same
  mask and latents as diffusers'), read beside the noised latent. Measured (`wan_lora_diffsynth_experts`,
  DiffSynth's own I2V `WanModel` at 12 input channels under its LoRA, the low-noise range): the four ranges
  equal ([0, 417), [417, 1000), [0, 358), [358, 1000)); prediction 1.0000000; loss 2.027656 against
  2.0276527; lowest of 40 adapter gradients 0.99999985. The Animate transformer's recipe is in
  `mlx-models-video.md`.
  `NFKMLXWanTransformerNet.recomputesBlocksInBackward` (on by default in `fineTune`, as the trainers enable
  `gradient_checkpointing`) runs each block through `NFKMLXCustomFunction.recomputed`, whose backward reruns
  it, so a step holds one block's activations. Of its two orderings (`mlx-runtime-gotchas.md`, "A recomputed
  block's backward needs two orderings"), the cotangent wait took 0.67 GB off a step and the parameter-gradient
  ordering 0.55 GB more. The loss and the gradients are bit-identical
  to the plain backward's, the plain backward held equal to itself first
  (`testRecomputingBlocksInTheBackwardKeepsTheGradients`), and so is every step's loss and trained adapter
  over three finetrainers steps at the 1.3B release's geometry with 2 blocks
  (`testRecomputingAtTheReleasedGeometryKeepsEveryStep`). `fineTune` runs float32 attentions longer than 1,024 tokens
  through `NFKMLXBlockedAttention` (`mlx-training.md`, "A long attention trains in query blocks").
  `testA13BLoRAStepOnReleasedWeights` runs three finetrainers steps on Wan 2.1 T2V 1.3B's released float32
  transformer from a 17-frame 480 × 832 example (7,800 tokens) the generator's stages build, umT5 at bfloat16
  and each stage released before the next loads, under `NFKMLXGPU.applyStandingLimits()`, and prints the
  footprint and memory after each stage and step (an LMC leg). Measured on a 32 GB M1 Max: umT5 encode 12.4 GB
  footprint, example build 11.6 GB MLX peak, network build 5.8 GB, each step 38–44 s with MLX peaks of
  10.84 / 11.03 / 11.03 GB over 6.1 GB held, under a bar of 12 GiB (2026-11-22; 11.39 / 11.58 / 11.58 GB with
  the cotangent wait alone). Before the clip evaluated its gradients first and the attention ran in blocks, a 9-frame
  step peaked at 25.1 GB and a 17-frame step pushed 12 GB to swap.
- `NFKMLXQwenImageNet` / `NFKMLXQwenImage` (`@objc`) — the Qwen-Image 2.1 DiT
  (`QwenImage21Transformer2DModel`, Qwen), the denoising transformer of a 7.1B text-to-image model.
  Single-stream like Z-Image: one sequence carries the caption and the image latents. Two things
  distinguish it. Attention is **block-causal** — `q >= kv or same image block` — so the caption is
  strictly causal while each image block (every condition image, and the target image) stays
  internally bidirectional; the port builds that as one dense additive mask, where the reference
  chooses between a flex `BlockMask` and a per-segment decomposition. And **`causal_condition`** makes
  the text and condition-image tokens modulate from `t = 0` rather than from the sampled timestep,
  which is what makes the prefix independent of the step; the port carries both timestep rows and
  selects per token with a gather. The condition images do not sit beside the caption, they sit INSIDE
  it at the slots the vision-language encoder reserved, each slot standing for a 2x2 group of latent
  tokens, so the caption is expanded four-fold at those positions and the latents are spliced in.
  The block holds no modulation of its own: one shared `modulation` projection feeds every block,
  which slices `[scale1, gate1, scale2, gate2]` out of it, gates through `tanh`, scales as `1 + scale`.
  A SwiGLU feed-forward (`proj` / `gate_layer` / `out`, ratio 3), affine-free layer norms, per-head RMS
  q/k norms, a **three-axis complex rotary** (axes `[16, 56, 56]` summing to headDim 128, θ 10000)
  whose image blocks are CENTERED on zero and whose table carries positions −1024…−1 after 0…8191 (the
  reference reaches the negative half by Python's negative indexing, so the port maps a signed position
  to its row). The caption projection normalizes with a **zero-centered RMS norm** whose stored weight
  is `scale - 1`, which an ordinary `RMSNorm` would read as a scale near zero. The timestep's sinusoid
  puts COSINE in the first half of the channels, and the timestep is cast to the model's dtype BEFORE
  the projection, which is worth a thousandth of a cosine on a bfloat16 release.
  Only `causal_condition` true is measured, which is what the release sets.
  Reference parity against diffusers (`run_reference.py qwenimage21`, tiny random config, one condition
  image and one target, two padded caption slots): rotary 0.9999999999999997, output
  0.9999999999995779. On the RELEASED 7.1B weights, both sides at the bfloat16 they ship in
  (`qwenimage21_real`): 0.9988178088700854, with the per-seam record showing where that number comes
  from — `img_in` 0.9999999999, `txt_in` 0.9999986, blocks 0/7/15/23/31 at 0.999944 → 0.999906, then
  `norm_out` 0.997864. The final adaptive norm subtracts each row's mean, and at bfloat16 the residual
  stream's mean carries most of its magnitude, so removing it amplifies the accumulated rounding by an
  order of magnitude; normalizing BOTH sides' own last-block output reproduces the same drop
  (0.999906 → 0.998060), which is a property of the precision rather than of either implementation.
  Structural against the released checkpoint: 297 tensors consumed, 0 missing, 0 mismatched, 0
  unaccounted. The release's keys are the module names but for `modulation.1.weight` (a `Sequential`
  whose first element is the activation) and `norm_out.linear.weight`.
  Its text encoder is `Qwen3VLForConditionalGeneration` at the 8B geometry,
  which `NFKMLXQwen3VL` reads from a release's `config.json` unchanged. Its sampler is
  `NFKMLXFlowMatchConfiguration.qwenImage21`: dynamic shifting over the 256…8192 sequence range (base
  0.5, max 0.9) and a terminal stretch onto 0.02, measured against the release's own scheduler config
  (`run_reference.py qwenimage21_scheduler`) at 4, 20, and 50 steps over two sequence lengths, worst
  sigma 1.8e-7 and worst timestep 1.8e-4. One release fact came out of that: the pipeline passes its
  OWN sigma ramp, `linspace(1, 1/steps, steps)`, rather than the scheduler's default ramp to
  `1/num_train_timesteps`, which is what `rampEndsAtStepFraction` carries. The FLUX presets carry it
  too; the SD3 presets do not (see the FLUX / SD3 entry below for the measurement that settled
  each). The weights are under the **Qwen Research License**
  (non-commercial), unlike the Apache 2.0 of the Qwen3-VL retrieval pair.
  The oracle runs in its own interpreter: diffusers 0.41.0.dev0 from git main (the released 0.31 in
  `sdvenv` carries none of these classes), torch 2.8, transformers 5.17, at
  `~/.inferkit-validation/qwenimagevenv/bin/python3.12`.

  **Layer streaming.** `NFKMLXQwenImageGenerator.plan(directoryURL:residency:budget:)` weighs each stage
  with its layers: the text-encoder directory as stored with the Qwen3-VL decoder's 36 layers, and the
  transformer as stored plus the float32 autoencoder with the transformer's 32 blocks. Where a stage does
  not fit on its own, `.automatic` and `.streamed` stage the release, and that stage holds its first layers
  that fit and reads the others from the release on every pass: the blocks on every step, the decoder
  layers on every prompt. `.resident` and `.staged` hold each stage whole and are refused where a stage is
  known not to fit. A streamed encoder loads the decoder alone (`model.language_model.*` and an untied
  `lm_head`), and the stage still weighs the vision tower and `lm_head` the prompt encoding never reads,
  as the catalog does. The generator reports `streamedLayerCount`, `streamedTextEncoderLayerCount`, and
  their bytes per pass; a registry load that streams reports the streamed residency, and a failed read
  throws after the encoding or the image that met it.

  `NFKMLXQwenImageStreamingTests` holds a streamed transformer to the held one bit for bit on a random
  six-block bfloat16 release, streaming one, four, and all six blocks over two passes, and the planner
  test streams each stage past the layers a budget holds beside it. On the released weights, a budget
  that holds about half of each stage's layers draws the staged generator's 256x256 image to the bit
  (`testTheReleaseDrawsThroughBothStreamedStagesWhatItDrawsThroughHeldOnes`).

  The memory tiers move as the catalog plans them: Qwen-Image 2.1 fits a 32 GB Mac streamed at an
  18.38 GB peak, where it was refused. 24 GB stays refused at an 11.82 GB minimum: the encoder stage's
  unstreamed 3.64 GB holds the vision tower, the embedding, and `lm_head`. A load that leaves the vision
  tower and `lm_head` in the release, as FLUX.2's trimmed encoder does, would lower that minimum by about
  2.4 GB.

- `NFKMLXQwenImageVAE` (`@objc`) — Qwen-Image 2.1's autoencoder (`AutoencoderKLQwenImage21`), which is
  not a new architecture: it is the Wan 2.2 residual VAE `NFKMLXWanVideoVAENet` already runs,
  SPECIALIZED TO ONE FRAME. In the reference its causal 3-D convolution subclasses `nn.Conv2d` — it
  squeezes the temporal axis away, runs a 2-D convolution, unsqueezes, and RAISES if handed a feature
  cache. Three things follow, and together they are the whole port: the checkpoint's convolution
  weights are 4-D rather than 5-D, every temporal kernel is 1 (the resamplers' `time_conv` becomes a
  1x1 convolution at stride 1), and for a single frame the temporal branches never execute at all,
  because the first chunk leaves their cache slots empty and that is the branch that skips them. The
  shipped network gained one configuration field, `imageOnly`, which collapses every temporal kernel,
  pad, and stride to one; Wan's own path is unchanged and its parity numbers are unmoved. The
  geometry is 64 latent channels over four spatial halvings (16x), base 96 encoding and 144 decoding,
  no patchify, and FOUR image channels rather than three. Loading translates three layouts: a spatial
  `Conv2d` takes `[out, kh, kw, in]`, a causal convolution the same weight with a temporal axis
  inserted, and the RMS normalizations store their scale with trailing singleton axes that flatten.
  Reference parity against diffusers on the released weights, first numeric run (`run_reference.py
  qwenimage21_vae`): encoder mean 0.9999999999995628, the pipeline's normalized latent
  0.9999999999996052, decoded image 0.9999999999995695.
  Customization: untrainable here. Neither QwenLM/Qwen-Image at 6b5e1f5 nor the Qwen-Image and
  Qwen-Image 2.1 releases carry autoencoder training code, and diffusers' generic autoencoder trainer
  loads plain `AutoencoderKL` only.
  Default request (2026-12-05): the image-only decoder keeps no frame cache, since the reference's
  convolution takes none, and each stage evaluates before the next reads it. From its last upsampling
  block on the decoder is local (3×3 convolutions, per-pixel norms, nearest upsampling, and the
  channel-to-space shortcut), so that part runs over row strips; a 1024² frame otherwise holds 1.2 GB maps
  there. One step of the whole pipeline at 1024² peaks at 24.94 GB active with the weights staged, from
  33.6 GB. Less the staged weights the request brings in, the overhead is 7.40 GB. The catalog estimate,
  24.9 GB plus the 4 GiB reserve against the 32 GB Mac's 22.8 GB budget, refuses it at every size.
- `NFKMLXQwenImagePipeline` — the Qwen-Image 2.1 text-to-image glue, chaining the vision-language text
  encoder, the block-causal DiT over the flow schedule, and the single-frame VAE. Two details of the
  glue belong to the model rather than to the sampler. The prompt is a RAW template string handed
  straight to the tokenizer (`<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>…`)
  rather than the chat template's rendering of it, because the two tokenize differently and the
  release expects this one; and the features the transformer reads are the text encoder's last layer
  BEFORE its final normalization, which the reference obtains by neutralizing that norm with a forward
  hook and which `NFKMLXLanguageNet.hiddenStates(fromEmbeddings:cache:multimodal:applyFinalNorm:)`
  now exposes. The parameter defaults to true, so every other consumer of the shared decoder is
  unchanged; the Pixtral fused pipeline re-measures at logits 1.0000002 with argmax exact at every
  position. The system turn's leading tokens are dropped from the features. The joint sequence's
  image mask is the caption's own mask with one slot appended per 2x2 group of target latents, and
  packing is a plain spatial flatten because 2.1 consumes latents unpatched.
  Measured in two places. The glue against diffusers' own `QwenImage21Pipeline` at tiny random models
  (`run_reference.py qwenimage21_pipeline`): final latents 0.9999999999998141 and the decoded image
  0.9999999999999997, and the reference was run both with and without the prefix KV cache it uses by
  default — the two agree to the last digit, which is what makes this port's single uncached path
  correct for both. The prompt encoding against the released 8B text encoder at its own bfloat16
  (`run_reference.py qwenimage21_text`, eager attention): the template tokenizes to the reference's ids
  exactly, the dropped system length matches, and the features agree at 0.9988784826733571 in
  aggregate with a per-token profile of 0.98462 at the first position and 0.99870 or better at all
  twenty-one others. That is the reference's own bf16 spread: its SDPA run agrees with its eager run
  at 0.99867 in aggregate, 0.97649 at the first position and 0.99873 at the second. The earlier
  0.99955 came from float32 M-RoPE tables that promoted every attention to float32, more precise
  than the reference's own bf16 run and unlike it.
  The seam records say what that first position is: it carries a MASSIVE ACTIVATION, a residual of
  norm about 9390 from layer 18 through layer 34, which the last two layers cancel down to 717. At
  bfloat16 the rounding of the large residual survives that cancellation as a few percent of the small
  result, and the token's own cosine tracks at 0.9999997 until layer 35 and then falls. Every other
  token of the twenty-two is of comparable magnitude and agrees to 0.9998 or better, so the aggregate
  reads one cancelling position rather than the encoder's agreement; the per-token floor is the
  measurement that says the arithmetic is right.
  Customization is OFFLINE-ONLY, on the same grounds as SDXL and FLUX. The transformer is 7.1 billion
  parameters, which is 14 GB at the bfloat16 it ships in before a single activation, and the reference
  recipe is a diffusion fine-tune whose backward pass holds the activations of thirty-two blocks over
  the full latent sequence. Adapters trained in Python merge into the released tensors and load through
  `NFKMLXQwenImage.loadWeights(into:fromDirectory:precision:)` like any other checkpoint, which is the
  route a consumer takes. Nothing about the port blocks a LoRA run; the working set does.

- `NFKMLXDPMSolverScheduler` / `NFKMLXUniPCScheduler` — the released multistep samplers SANA and Wan use,
  ported in their flow-prediction configurations. Both are value types with no weights, so both are
  verified exactly against diffusers with no downloads (`run_reference.py dpm_solver`, `ltx` env;
  `unipc`, `wananimate` env): a fixed velocity sequence is run through the reference and this port, and
  the whole sample trajectory is compared step by step (worst |difference| 1.7e-6 and 1.2e-7), with the
  sigma schedule exact. UniPC follows diffusers 0.40, whose flow sigmas are `linspace(1, 1/1000, n + 1)[:-1]`
  in float64, shifted, with the first lowered by 1e-6 where it is 1; diffusers 0.36 built
  `1 − linspace(1, 1/1000, n + 1)` reversed, which puts some timesteps one unit lower (four steps: 999,
  899, 749, 499 against 999, 900, 750, 500). A one-unit timestep moved Wan 2.2 A14B's low-noise expert to
  a cosine of 0.999 in one forward, which is how the difference was found. **`NFKMLXDPMSolverScheduler`** is DPM-Solver++ (`algorithm_type: dpmsolver++`, `solver_order: 2`,
  `solver_type: midpoint`, `final_sigmas_type: zero`): each step converts the flow velocity to a data
  prediction `x0` and takes a first- or second-order multistep update, the coefficients computed as
  `Float` scalars (so the `log 0` at the terminal zero sigma resolves to a clean `x0`) and applied to the
  `MLXArray`. **`NFKMLXUniPCScheduler`** is UniPC (`solver_order: 2`, `solver_type: bh2`, `predict_x0`):
  a predictor-corrector — from step 1 on it corrects the previous sample before predicting the next — with
  the order-2 corrector's 2×2 `B(h)` linear system solved in closed form. Both take their flow sigma ramp
  from the release's `flow_shift` (SANA 3.0, Wan 5.0) and truncate the flow timesteps to integers as
  diffusers does. The `NFKMLXFlowMatchScheduler.sana`/`.wan` presets remain for a caller who wants the
  plain rectified-flow sampler, but the pipelines now run the released multistep samplers.
- `NFKMLXSD3TransformerNet` — the Stable Diffusion 3 MMDiT (`SD3Transformer2DModel`, Stability AI), the
  sixth DiT family and the flagship of the SD3.x line. Dual-STREAM: the image latent tokens and the text
  tokens each carry their own query/key/value projections, feed-forward, and adaptive-norm modulation
  (`norm1`/`norm1_context`, `ff`/`ff_context`), while attention runs jointly over the concatenation
  (`JointAttnProcessor2_0`: the image adds `add_*_proj` text keys and values, concatenates `[image,
  text]` on the sequence, and splits back). This is a different design from Z-Image's single-stream,
  which shares weights per layer. The last block runs `context_pre_only` — the text stream contributes
  keys and values but drops its own output and feed-forward, since nothing downstream reads the text.
  Conditioning is `time_text_embed` (a sinusoidal timestep MLP plus the pooled-text projection, summed);
  the text sequence enters through `context_embedder` (4096 → inner). The patch embed is a stride-2
  convolution plus a sincos positional table precomputed at `pos_embed_max_size²` and CENTER-CROPPED to
  the latent grid (the table is a persistent buffer, loaded from the checkpoint and cropped). The final
  `AdaLayerNormContinuous` + `proj_out` unpatchify via `nhwpqc->nchpwq`. SD3.5 adds two things over
  SD3.0: RMS query/key normalization (`qk_norm`), and — on SD3.5-**medium** (MMDiT-X), not the large —
  Dual attention (`SD35AdaLayerNormZeroX` giving nine modulation chunks, a second image-only `attn2`
  gated in beside the joint one). Reference parity against diffusers at a tiny random configuration
  that exercises the dual attention, the RMS q/k norm, the `context_pre_only` last block, and the
  cropped positional table (patch seam 0.9999999999999942, velocity cosine 0.9999999999999865). Two
  facts were load-bearing: `SD35AdaLayerNormZeroX` appends `(shift_msa2, scale_msa2, gate_msa2)` after
  the six (indices 6/7/8, not 8/6/7 — a moderate error localized to the dual layer); and the timestep /
  pooled-text embedders name their linears `linear_1` / `linear_2` (real submodules), not a
  `nn.Sequential`. Module keys mirror the release exactly, so `loadWeights` transposes only the 4-D
  patch-embed convolution to NHWC. `configuration(fromHuggingFace:)` reads `transformer/config.json`;
  presets `.sd3Medium` (2B, 24 layers, no qk-norm), `.sd35Medium` (2.5B, 24 layers, RMS qk-norm, dual
  attention 0…12, `pos_embed_max_size` 384), `.sd35Large` (8B, 38 layers × 38 heads, RMS qk-norm, no
  dual attention). Held to the released headers by shape: SD3.5-large 1227 tensors, SD3.5-medium 909
  (the dual-attention path), each 0 missing, 0 mismatched, 0 unaccounted. Oracle `run_sd3`, `IK_PARITY_SD3`.
  At reference parity on the released SD3.5-medium at float32 against diffusers' own transformer and VAE
  (`run_reference.py sd35_release`: a 512-pixel latent, a 333-token joint sequence, timestep 750): the
  patch embedding 0.99999999999986; after block 0, the first dual-attention block, image 0.9999999999995
  and text 0.9999999999992; after block 12, the last dual-attention block, image 0.99999999999999 and
  text 0.9999999999998; the velocity 0.99999999999971. The VAE, byte-identical across SD3.5-medium,
  -large, and -large-turbo by LFS hash, decodes at 0.9999999999907 and encodes at 0.9999999999946. The
  three releases also share their text encoders, each already at parity elsewhere: CLIP-G is byte-identical
  to SDXL-Turbo's second tower, CLIP-L is SDXL's first tower with its projection, and all 219 T5-XXL
  tensors equal the LTX-Video T5's rounded to fp16. `IK_VAL_SD35_MEDIUM`, `IK_PARITY_SD35_MEDIUM`.
  The released SD3.5-large and SD3.5-large-turbo transformers are measured the same way on
  four-block cuts (`truncate.py <repo> <out> 4 --diffusers-transformer`: the first three blocks and
  the final `context_pre_only` block; the cut carries no VAE), `NFKMLXSD35ReleaseTests` reading
  `IK_VAL_SD35_LARGE` / `IK_PARITY_SD35_LARGE` and `IK_VAL_SD35_LARGE_TURBO` /
  `IK_PARITY_SD35_LARGE_TURBO`: Large patch 0.99999999999983, block 0 image / text 0.99999999999985
  / 0.99999999999954, block 2 image / text 0.99999999999983 / 0.99999999999941, velocity
  0.99999999999951; Large Turbo patch 0.99999999999981, block 0 image / text 0.99999999999984 /
  0.99999999999953, block 2 image / text 0.99999999999981 / 0.99999999999945, velocity
  0.99999999999950. Large Turbo is Large's geometry with distilled weights:
  `transformer/config.json` is identical between the two releases, so the catalog row
  (`sd3.5-large-turbo`, `NFKMLXCatalogImage.sd3AdditionalReleases`) is what differs: 4 steps and a
  guidance of 0, which the registry sets on the generator; the scheduler's four-step sigmas over
  its own ramp under the static shift are 1, 0.8576, 0.6021, 0.0089
  (`NFKMLXFlowMatchSchedulerTests`). The other releases' cards set their own defaults:
  - SD3.5 Large → 28 steps at guidance 3.5 (catalog row and registration);
  - SD3.5 Medium → 40 steps at 4.5. The generator's factory sets it for a release whose transformer
    has dual-attention layers (MMDiT-X; `NFKMLXSD3Release.sampling`), since Medium is the only one;
  - SD3 Medium → the generator's own 28 at 7.
  Both registration paths, the catalog's and the load options' (`NFKMLXOptionRegistrations`), apply
  these through `NFKMLXCatalogImage.releaseSampling(named:)`.
  The image size is bounded by the positional table: a side whose patch count passes
  `pos_embed_max_size` (192 → 3072 pixels for SD3 Medium, SD3.5 Large and Turbo; 384 → 6144 for SD3.5
  Medium) is refused before the text towers load, with the reference's `cropped_pos_embed` wording
  (`NFKMLXSD3TransformerNet.checkPositionGrid`). The ControlNet generator applies the same check against
  the smaller of the base transformer's table and the ControlNet's own, where it carries one
  (`NFKMLXSD3ControlNetGenerator.positionGrid(base:controlNet:pixelsPerLatent:)`).
  The transformer streams its blocks (`NFKMLXSD3TransformerNet.loadWeights(into:from:precision:converting:streamed:)`,
  `layerStream`). The generator plans its pipeline stage with the 38 blocks as the stage's layers, so
  SD3.5 Large streams where Metal recommends a working set below about 24.6 GB (16.3 GB of bf16
  transformer, 0.34 GB of float32 autoencoder, and the 4 GiB reserve, over the 0.85 working-set share);
  a 32 GB machine (26.8 GB recommended) holds it whole. `velocities(_:conditions:timestep:)` runs a
  guided step's two predictions through each block in turn, each the value its own pass computes, so a
  streamed block is read once per step. The pipeline stops at the step that met a failed read, and the
  generator throws it. The catalog counts the layers of the transformer stage only
  (`NFKMLXLoadProfile.streamedStage`); the text encoders stage whole. Measured on the whole 8B at float32,
  streamed (19 of 38 blocks, 7.94 GB read per pass), against diffusers built on the meta device with each
  block read as its forward reaches it (`run_reference.py sd35_layerwise`; `SD35_CHECK=1` holds the
  four-block cut bit-identical to a whole load), `IK_VAL_SD35_LARGE_RELEASE` /
  `IK_PARITY_SD35_LARGE_LAYERWISE`: patch 0.99999999999983; block 0 image / text 0.99999999999985 / 0.99999999999954; block 37 image 0.99999999999595; worst seam block 35 text 0.99999999999481; velocity 0.99999999999879. The four-block cut streams to its held velocity
  exactly. Held adapters work beside streamed blocks, their detours counted in the pipeline stage ("Held
  adapters beside streamed blocks" in the FLUX.1 entry). With a batch above one at half precision,
  `NFKSD3Attention`'s output projections compute `matmul(x, layer.weight.T) + bias` directly, which skips any
  detour on `to_out.0` and `to_add_out`, held or streamed; the generator runs each condition at a batch of one.
- `NFKMLXFluxTransformerNet` — the FLUX.1 transformer (`FluxTransformer2DModel`, Black Forest Labs), the
  seventh DiT family. Two block kinds. The double-stream blocks (`transformer_blocks`) are MMDiT
  joint-attention blocks like SD3's, but concatenate `[text, image]` (text first, the opposite of SD3)
  and carry RMS q/k norm and an axial rotary. The single-stream blocks (`single_transformer_blocks`)
  concatenate the two streams and run a parallel attention-and-MLP over the join under one adaptive-norm
  gate (`AdaLayerNormZeroSingle`, three chunks): `proj_out([attention ‖ act(proj_mlp)])`, gated into the
  residual, then split back. Position is a 3-axis rotary (`FluxPosEmbed`, `get_1d_rotary_pos_embed` with
  `repeat_interleave_real`, adjacent-pair rotation) over the token ids — text ids all zero, image ids
  the `(0, row, col)` grid — whose axes must sum to the head dimension. Conditioning is
  `time_text_embed`: the timestep, an optional guidance embedding (the guidance-distilled `[dev]`
  carries one, `[schnell]` does not), and the pooled CLIP-L projection, summed; the timestep and
  guidance are scaled by 1000 inside the forward. FLUX operates on a packed latent (`x_embedder`:
  64 → inner), and `proj_out` returns the packed velocity (the pipeline unpacks). FLUX conditions on the
  T5-XXL sequence and the CLIP-L pooled embedding (no CLIP-G, no CLIP sequence). Reference parity
  against diffusers at a tiny random configuration covering both block kinds, the guidance embedding,
  the axial rotary, and the `[text, image]` order (velocity cosine 0.9999999999998679, first Swift run).
  Reuses the SD3 shared helpers (`NFKSD3AdaLinear`, `NFKSD3FeedForward`, `NFKSD3MLP`,
  `sd3AffineFreeLayerNorm`, `sd3TimestepEmbedding`). Every weight is at most 2-D, so `loadWeights` needs
  no transpose. `configuration(fromHuggingFace:)`; presets `.dev` / `.schnell` (both 19 double + 38
  single blocks, 24 heads × 128). Held to the released headers by shape: FLUX.1 [schnell] 1156
  tensors, FLUX.1 [dev] 1160 (with the guidance embedder), each 0 missing / mismatched / unaccounted.
  Oracle `run_flux`, `IK_PARITY_FLUX`. The released FLUX.1 [schnell] transformer is also at numeric parity
  against diffusers on a tiny-spatial input (4 image tokens) at the bfloat16 it ships in: velocity
  0.9999831167429072 (`run_reference.py flux_real`, `IK_PARITY_FLUX_REAL` / `IK_VAL_FLUX_SCHNELL`, from the
  ungated `cocktailpeanut/xulf-s` mirror). The 12B transformer needs ~24 GB resident, so the check runs
  where the machine can hold it, on the held load of `testStreamedFluxHeldAdaptersMatchTheReference`. The catalog measures `black-forest-labs/FLUX.1-dev` at
  `45d95c49` and `FLUX.1-schnell` at `169573f5`, Black Forest Labs' commits of 2026-11-19, which change
  `README.md` and no file the download fetches (`3de623fc` and `741f7c3c` before them).
  **Streaming (2026-12-07).** The transformer streams blocks from both stacks under one index: the 19 double
  blocks take 0 to 18 and the 38 single blocks 19 to 56 (`block(ofKey:doubleBlocks:)`,
  `loadWeights(into:from:precision:converting:streamed:)`, `layerStream`, `verifyStream()`).
  `NFKMLXLayerStream.vacating(_:of:keyPrefix:directory:precision:converting:layerOf:shaping:)` names each
  placeholder under its own stack. A pass without a stream runs the forward unchanged, and a ControlNet's
  residuals add after the block's turn. At bfloat16 a double block is 679,662,592 bytes and a single block
  283,183,616 (the ControlNet's measured five and ten blocks total 6,230,149,120), so the 57 blocks are
  23,674,566,656 bytes. `NFKMLXFlux.plan(directoryURL:configuration:heldBesideTransformer:residency:budget:)`
  plans the pipeline stage (the transformer's files and the autoencoder, plus the ControlNet for
  `NFKMLXFluxControlNetGenerator`) with the blocks as its layers. `.automatic` and `.streamed` hold the first
  blocks that fit and stream the rest, so single blocks go first. `.resident`, `.staged`, and `.paged` hold the
  transformer whole, and the stage bytes they plan with are the file sizes they planned with before. The stage
  streams where Metal recommends a working set below about 33.2 GB (23.95 GB of transformer and autoencoder
  files and the 4 GiB reserve, over the 0.85 share). By the planner's rule a 32 GB machine (26.8 GB) holds the
  19 double blocks and 13 single blocks and reads 25 single blocks, 7.08 GB, per step. Measured on the released
  [schnell] transformer (`testTheStreamedSchnellTransformerComputesItsHeldVelocityOnReleasedWeights`, blocks
  12 to 56 streamed): max difference from held 0, cosine 0.9999952 against `IK_PARITY_FLUX_REAL`, 15,518,615,552 bytes
  per pass read in 21.1 s, load and pass 36 s. The facade at 256 × 256, two steps, the first 12 blocks held
  (`testTheSchnellFacadeDrawsThroughItsStreamedTransformer`, `IK_VAL_FLUX_SCHNELL_FULL`): 45 blocks
  streamed, 15,518,615,552 bytes per step, both steps in 80 s. Held adapters
  work beside streamed blocks (the shared mechanism is under "Held adapters beside streamed blocks" below). The
  catalog offers `streamed` for
  the three FLUX.1 entries and counts the layers of the `transformer` directory only, never the ControlNet held
  beside it (`NFKMLXFactsRecipe.streamedStages`). The releases are gated and their transformer headers unread
  (HTTP 403), so the layer facts wait on `measure.py --models flux.1-schnell,flux.1-dev,flux.1-controlnet` with
  a valid `HF_TOKEN`. That measurement also reads T5-XXL's headers, and the load plan counts T5-XXL at the
  float32 it loads at, about 19.3 GB with CLIP-L, above the 18.48 GB a 32 GB tier's plan holds. The factory
  stages that stage without a refusal.
  **T5-XXL streaming and the bf16 text encoder (2026-12-07).** `NFKMLXFlux.plan(directoryURL:configuration:
  heldBesideTransformer:residency:budget:textEncoderType:)` returns an `NFKMLXFluxPlacement`. Its text-encoder
  stage is CLIP-L's file and T5-XXL's footprint at `textEncoderType`, with T5-XXL's blocks 1 to 23 as its
  layers, so `.automatic` and `.streamed` stream T5 where the stage does not fit and hold CLIP-L, the
  embedding, and block 0. A plan that streams stages the release, so the stages load in turn, and the core
  planner gives each streamed stage the budget less the reserve, that stage's streamed minimum, and the load
  overhead, never the other stage's bytes. The T5 stream reads nothing ahead between prompts (the T5 entry's
  "Streaming"), so a streamed text-encoder stage leaves nothing behind when the transformer loads.
  `testEachStageStreamsAgainstTheBudgetBesideItAlone` holds the two streams to plans of each stage alone. At
  float32 the stage is 19,295,386,976 bytes from the [schnell] headers: CLIP-L 246,144,352, the embedding, block 0, and
  the final norm 1,298,194,432, and 23 blocks of 771,784,704. A 32 GB tier (18.485 GB beside the reserve) holds blocks
  0 to 19 and reads blocks 20 to 23, 3,087,138,816 bytes, per prompt; the stage at bf16, 9,770,765,664 bytes,
  fits whole. The facade and `NFKMLXFluxControlNetGenerator` check `verifyStream()` after each prompt, report
  `streamedTextEncoderLayerCount` and `streamedTextEncoderBytesPerPass`, and the registry reports the streamed
  residency where either stage streams. T5-XXL runs at float32 by default; the factories' `bfloat16TextEncoder`
  (`fluxWithDirectoryURL:residency:bfloat16TextEncoder:error:`, `generatorWithDirectoryURL:controlNetDirectoryURL:
  residency:bfloat16TextEncoder:error:`) loads it at bf16 and `encodesInFloat32` reports the choice. SD3's
  widen-where-it-fits is not used: it would pick bf16 wherever float32 does not fit whole, where FLUX.1 holds
  float32 and streams it. The catalog does not offer the bf16 text encoder until `flux_t5_xxl_bf16` passes (the
  T5 entry); the option it then takes is a precision choice for the text-encoder stage, float32 the default,
  with `fallbackPrecision` bfloat16, the decoder families' rule. The catalog names `text_encoder_2` among the
  FLUX.1 streamed directories with `heldLayerCounts` of 1 for block 0, so the text-encoder stage counts T5's
  layers and never CLIP-L's; with the headers unread the tiers stay refused, and `measure.py --models
  flux.1-schnell,flux.1-dev,flux.1-controlnet` fills both stages' layer facts.
  **Held adapters (2026-11-05).** `NFKMLXFluxAdapters.hold` reads diffusers' `transformer.<layer>.lora_A` /
  `lora_B` (scaled by `lora_adapter_metadata` or a layer's `alpha`, else 1), kohya's `lora_unet_<layer>` and
  Black Forest Labs' `diffusion_model.<layer>`. The last two name the original model, through
  `originalLayers(doubleBlocks:singleBlocks:)`: a double block's `img_attn.qkv` / `txt_attn.qkv` and a single
  block's `linear1` split their up half by each target's outputs over a shared down half, and the final layer's
  `adaLN_modulation.1` swaps its halves onto `norm_out.linear`, whose scale and shift diffusers orders the other
  way. A [dev] adapter's guidance-embedding part is left out on [schnell], as diffusers leaves it out; any other
  missing layer is refused. `NFKMLXFlux` attaches the adapters inside its pipeline stage's loader, so a staged
  release holds them again at each load. Parity (`testStreamedFluxHeldAdaptersMatchTheReference`, its held load,
  `run_reference.py flux_adapters`, `IK_PARITY_FLUX_ADAPTERS`): `strangerzonehf/Flux-Super-Realism-LoRA` (kohya)
  at 0.8 with Hyper-SD's eight-step FLUX adapter (diffusers) at 0.6, on `run_flux_real`'s input at bfloat16,
  against diffusers' FLUX loader with `set_adapters`: velocity 0.99999434, base transformer 0.99999610, the
  adapters' change 0.99910, and at strength 0 the adapted record reads 0.99534. The change is a tenth of the
  velocity's norm and each bfloat16 side carries the base distance, which together put the change near 1 − 1e-3.
  **Held adapters on the other diffusion transformers (2026-11-10).** `NFKMLXDiTAdapters` is the shared reader;
  `NFKMLXFluxAdapters` is FLUX.1's layout over it, its tables, scaling, swap, and guidance rule unchanged, and the
  FLUX.1 parity above reads the same figures through it. A layout (`NFKMLXDiTAdapterLayout`) carries the family's
  original-model table, prefix renames from diffusers' names to the port's, the layers left out where the
  transformer lacks them, the half-swapped targets, and a per-layer refusal. A file is read in the first layout
  its names match:
  - diffusers' `transformer.<layer>.lora_A/lora_B`, scaled by a layer's `alpha` where the file stores one, else by
    `lora_adapter_metadata`, else by an `adapter_config.json` beside the file (PEFT's `save_pretrained`
    directory), else 1;
  - kohya's `lora_unet_<layer>` through the underscored original table, else through the port's own module paths
    with each dot read as an underscore (a name that reads as two layers is refused);
  - `diffusion_model.<layer>` or `base_model.model.<layer>`, an original-model or a diffusers name;
  - diffusers' names with no prefix, as a ComfyUI copy writes them.
  The families and what each departs in:
  - FLUX.2: Black Forest Labs' and kohya's names follow diffusers' `_convert_non_diffusers_flux2_lora_to_diffusers`
    and `_convert_kohya_flux2_lora_to_diffusers`; `final_layer.adaLN_modulation.1` maps to `norm_out.linear`
    without FLUX.1's half swap. diffusers' kohya converter drops the guidance, final-modulation, and stream
    modulation layers; the reader holds them, as the original model's trainers adapt them.
  - Z-Image: the original model's attention `out` is `to_out.0`. Stable Audio: the `timestep_proj`,
    `global_proj`, and `cross_attention_proj` Sequentials sit under the port's `layers.`, and the
    `preprocess_conv` / `postprocess_conv` adapters are refused (Conv1d in diffusers, held as Linear here).
    SANA: the 1×1 convolutions take a convolution detour; the depthwise `ff.conv_depth` is refused.
  - LTX-Video holds diffusers' names as they are.
  Each generator holds the adapters inside its staged pipeline loader, so a stage load holds them again, and its
  backend runs the request's strengths (`NFKParameterAdapterStrengths`) around generation.
  Parity, against diffusers' loaders with `set_adapters` (or PEFT on the transformer where diffusers has none):
  - FLUX.2 [klein] 4B at float32, `Limbicnation/pixel-art-lora` (diffusers, rsLoRA, scale 16) at 0.8 with
    `mikkoph/mikkoani-klein4b` (kohya) at 0.6: output 0.9999999999973, base 0.99999999990, the adapters' change
    0.99999999995. The pixel-art adapter's ComfyUI copy reads the same layers and halves at scale 1, as ComfyUI
    reads a file with no alpha or metadata; the README's ComfyUI strength of 0.85–1.4 reflects that.
  - Made adapters (PEFT `get_peft_model` with drawn halves, one saved as a PEFT directory and one in diffusers'
    layout), at 0.8 and 0.5: SD3.5 Medium at float32 output 0.99999999999926, change 0.99999999999872; LTX-Video
    0.9.0 at float32 0.99999999999611, change 0.99999999999598; Stable Audio Open at float32 (PEFT placed on the
    transformer, which diffusers gives no LoRA loader) 0.99999999999711, change 0.99999999999699; SANA at a tiny
    configuration 0.99999999999997, change 0.99999999999996.
  - Z-Image-Turbo runs at bfloat16: its float32 transformer (24.6 GB) does not fit a 32 GB Mac's working set.
    The oracle runs the reference at float32 as well, and the port's 1 − cosine against it stays inside the
    reference's own bfloat16 1 − cosine against it (`assertInsideBFloat16Floor`), with
    `tarn59/pixel_art_style_lora_z_image_turbo` at 0.8 and `suayptalha/Z-Image-Turbo-Realism-LoRA` at 0.6: the
    output at 0.94 of the floor, the base at 0.79, the adapters' change at 0.85. Bfloat16 against bfloat16 the
    output reads 0.99965 and the base 0.99952, which is why fixed bars of 0.99999 missed.
  - Qwen-Image 2.1 holds no adapters yet. Its base transformer at bfloat16 sits 1.7% past the reference's own
    bfloat16 floor against float32 (`run_reference.py qwen_image_adapters`, which records both), so the
    adapters' measurement waits on localizing that rounding placement.
  **Held adapters beside streamed blocks (2026-12-07).** FLUX.1, Z-Image, and SD3 hold adapters on a streamed
  transformer through one mechanism in `NFKMLXAdapterLayers.swift` and `NFKMLXLayerStreaming.swift`:
  - The base product. `NFKMLXAdaptedLinear` and `NFKMLXAdaptedConv2d` keep the layer they replace
    (`detourList.base`) for its rounding: `NFKLinear` on a one-row half-precision input (every modulation),
    `NFKConv2d`. A stream writes a block's weights into the adapted layer by key path, which leaves the base on
    the old arrays. `followWeights()` hands the base the adapted layer's arrays where either identity changed,
    at each forward, and the stream calls `NFKMLXAdapterLayers.followWeights(in:)` after `install`, `release`,
    and `vacate`, so a block between its turns holds no weights through a base either. A held layer's arrays
    never change, so its forward adds two identity comparisons.
  - Detour shapes. `vacating` records each streamed layer's module path (`layerPaths`), and
    `NFKMLXLayerStream.installed(parameterAt:)` returns a parameter's installed shape and type (the rule
    `install` applies, `installedType(of:)`). `NFKMLXAdapterLayers.weightGeometry(of:at:stream:)` reads a
    layer's own weight, or the stream's for an empty placeholder. `NFKMLXDiTAdapters.hold(_:in:layout:stream:)`
    and `NFKMLXDecoderAdapters.detour` take the stream; the three families pass their `layerStream`.
  - The plan. `NFKMLXDiTAdapters.heldBytes(_:dtype:)` counts every down and up half a file's header lists at
    the type the transformer holds: FLUX.1's stored type (`NFKMLXFlux.storedFloatingType(inDirectory:)`),
    bfloat16 for Z-Image and SD3. Each factory adds it to what it holds beside the transformer
    (`heldBesideTransformer`, `NFKMLXZImageGenerator.plan`'s `heldBeside`, SD3's pipeline stage), so the
    detours stay resident and the plan streams the blocks they leave no room for. A file that cannot be read
    counts 0, and the hold reports it, at construction for a resident load and at the first image for a staged
    one.
  - A quantized layer of a streamed block refuses an adapter (`NFKMLXAdapterLayers.requireHeld`); none of the
    three streams a quantized transformer. A convolution detour reads its geometry the same way, though no
    streamed block of the three holds a convolution; SD3's patch embedding stays held.
  Tests at tiny configurations, bit-identical (`NFKMLXFluxStreamingTests`, `NFKMLXZImageStreamingTests`,
  `NFKMLXSD3StreamingTests`, fixtures in `NFKMLXStreamedAdapterTestSupport`): a streamed transformer with two
  adapters (diffusers' layout plus kohya's or the original model's) against the held one at two loaded
  strengths, three run strengths, and 0 (which is the unadapted transformer), at bfloat16 and float32, with
  every streamed block's bases empty between turns and its modulations' bases still `NFKLinear`; adapters held
  before `loadWeights(…streamed:)` vacates the blocks compute the same values. On released weights,
  `testStreamedFluxHeldAdaptersMatchTheReference` (blocks 2, 9, 18, 19, 37, 56) and
  `testStreamedZImageHeldAdaptersMatchTheReference` (main layers 1, 8, 15, 22, 29) compare the streamed
  velocities with the held ones element for element and hold the held tests' bars. Streamed and held agree
  bit for bit, adapted and base, so each streamed run reads its held figures. FLUX.1: velocity cosine
  0.9999943, base 0.9999961, the adapters' change 0.9991019, control at strength 0 0.9953414. Z-Image, bf16
  against the float32 reference over the reference's bf16 floor: output 0.934, base 0.785, change 0.850;
  control at strength 0 0.9808577.
- `NFKMLXFlux2TransformerNet` — the FLUX.2 transformer (`Flux2Transformer2DModel`, Black Forest Labs).
  It keeps FLUX.1's two block kinds and changes four things. MODULATION LIVES ON THE MODEL: three
  heads (`double_stream_modulation_img`, `…_txt`, `single_stream_modulation`) are evaluated once from
  the timestep embedding and every block of that kind reads the same vector, so the checkpoint carries
  three modulation tensors where FLUX.1 carries one per block. The feed-forward is a SwiGLU whose gate
  is the first half of one fused `linear_in`. The single-stream block is a parallel block in the
  ViT-22B sense: `to_qkv_mlp_proj` produces query, key, value and both SwiGLU halves, and `to_out`
  takes the attention output concatenated with the gated MLP (FLUX.1 keeps `proj_mlp` and `proj_out`
  separate under a GELU). The rotary runs over FOUR axes at theta 2000, and the text ids carry the
  token index on the fourth axis rather than being all zero — the `NFKFluxRope` table already loops
  over the declared axes, so it is reused unchanged. Every linear is bias-free and there is no pooled
  text embedding: the conditioning is the timestep plus the guidance scale. `jointAttentionDim` is
  three times a language model's width because the release concatenates three of its layers per token
  (FLUX.2 [dev] Mistral-Small 3 at 5120, FLUX.2 [klein] Qwen3 at 2560). Reference parity against
  diffusers at a tiny random configuration on the first numeric run: velocity cosine
  0.9999999999999934, with the conditioning 0.9999999999999806, the shared double- and single-stream
  modulation 0.999999999999973 / 0.9999999999999812, and the first double block's two streams
  0.9999999999999974 / 0.9999999999999977. Oracle `run_flux2` (no checkpoint, the `qwenimage`
  environment — `Flux2Transformer2DModel` needs a diffusers newer than the `sd`/`ltx` ones carry),
  `IK_PARITY_FLUX2`. Presets `.dev` and `.klein4B`; `configuration(fromHuggingFace:)` reads a released
  `transformer/config.json`. Held to the released headers by shape on FLUX.2 [klein] 4B, 169 tensors,
  0 missing / mismatched / unaccounted — the ONE FLUX.2 release that is not gated, so the inventory is
  Black Forest Labs' own rather than a mirror's.

  **What the gate withholds, and what replaces it.** FLUX.2 [dev] is gated, and accepting a license is
  a user action. The published parameter total substitutes for the headers exactly: summing the
  declared `.dev` module gives 32,223,281,152, the release's own figure to the tensor, qk-norm vectors
  included, and the same sum over `.klein4B` gives 3,875,544,576, which the shape walk confirms
  independently. `testFlux2DevParameterTotalMatchesTheRelease` asserts both, and `.klein9B` beside
  them at 9,078,581,248.

  The 9B split shows what a parameter total cannot do. It pins 32 heads, the 12288-wide text sequence
  and the absent guidance embedding, and leaves the double/single split open, because a double block
  costs exactly two single blocks and seventeen splits reach the same total. `.klein9B` was therefore
  left undeclared until a 9B release was reachable. `FLUX.2-klein-base-9B` opened first, and its
  `transformer/config.json` states `num_layers` 8 and `num_single_layers` 24; its own `_name_or_path`
  is the klein-9b conversion directory, so the two releases share the geometry. 233 tensors consumed,
  0 missing, 0 mismatched, 0 unaccounted. The lesson generalizes: a total constrains a geometry, and
  only the release decides among the arrangements that satisfy it.

  **The autoencoder and the text front end ship.** `AutoencoderKLFlux2` is the ordinary diffusers
  `AutoencoderKL` at 32 latent channels, which `NFKMLXSDAutoencoder` already builds: the preset is
  `NFKMLXSDVAEConfiguration.flux2` (quantization convolutions kept, no scalar scale or shift). What is
  new is `NFKMLXFlux2LatentCodec`, which carries the two pieces that belong between the autoencoder and
  the transformer — a 2×2 latent patching into the transformer's 128 channels, and the `bn` BatchNorm
  whose RUNNING STATISTICS whiten the patched latent in place of the `scaling_factor`/`shift_factor`
  every earlier release carries. The patching order is the trap: the reference's
  `permute(0, 1, 3, 5, 2, 4)` puts a channel's four sub-pixel offsets adjacent, so a pixel-unshuffle
  grouped by spatial position gives the same shape with different contents, and this package works
  channels-last where the reference works channels-first. Measured against diffusers: latent
  0.9999999999999983, patching and whitening 0.9999999999999988, decode 0.9999999999998801, with the
  decoder walked stage by stage (`post_quant_conv`, `conv_in`, `mid_block`, `up_blocks.0`,
  `conv_norm_out`) so a divergence names a stage. Oracle `run_flux2_vae`, `IK_PARITY_FLUX2_VAE`.
  Customization: `NFKMLXFlux2LatentCodec` is untrainable. It holds only the BatchNorm running statistics
  (the reference builds `bn` with `affine=False`), so a gradient has nothing to move, and
  black-forest-labs/flux2 publishes no training code. The autoencoder itself shares
  `NFKMLXSDAutoencoder`'s row; diffusers' `train_autoencoderkl.py` (L2, 0.5 × LPIPS, KL at 1e-6, a
  PatchGAN built fresh and switched on at step 50,001, AdamW at 4.5e-6) is a generic route, not BFL's
  recipe.

  That walk found a defect in SHARED code, not in FLUX.2: `NFKSDResnetBlock` normalized at the UNet's
  eps 1e-5 while diffusers builds every autoencoder block with `resnet_eps=1e-6`. See the entry in
  `mlx-runtime-gotchas.md`; the epsilon is now the caller's, and the FLUX.1, SD 1.5 and upscaler rows
  in `Docs/model-parity.md` moved because they had been recording the bug.

  `NFKMLXFlux2TextEncoder` is the text front end. The conditioning is not a language model's output:
  the release reads THREE intermediate hidden states and concatenates them per token, which is why
  `jointAttentionDim` is three times the text model's width (FLUX.2 [klein] reads a Qwen3 at layers
  9, 18 and 27; FLUX.2 [dev] reads Mistral-Small 3 at layers 10, 20 and 30 of 40, which this package
  now runs as `NFKMLXLanguageConfiguration.mistralSmall3`). The layers are DERIVED rather than
  written down: `jointAttentionDim / hiddenSize` gives how many states are read, and the encoder
  spaces them evenly over the stack, so 15360 / 5120 = 3 selects 10, 20 and 30. The prompt pads on the RIGHT and the whole padded sequence is encoded, so the pad positions'
  own states reach the transformer and the attention mask is load-bearing: measured on the reference,
  masking leaves the real tokens identical (cosine 1.0) and moves the pad positions by 1.2e-2, taking
  the whole embedding to 0.9993. `NFKMLXLanguageNet.layerStates` therefore takes an optional
  `keyPadding`, nil-defaulted so every existing caller is unchanged. Conditioning cosine
  1.0000000000000013 against the reference's own `_get_qwen3_prompt_embeds`, every hidden state exact.
  Oracle `run_flux2_text`, `IK_PARITY_FLUX2_TEXT`.

  The [dev] front end is measured on its own record, because Mistral differs from Qwen3 in two ways
  the arithmetic sees: it does not normalize queries and keys per head, and its head width is stated
  rather than implied (`head_dim` 128 against a 5120 residual over 32 heads, which divides to 160).
  Conditioning cosine 1.0 against transformers' own `MistralForCausalLM`, every hidden state at or
  above 0.9999999999999976, with the mask-off control at 0.9995260. Oracle `run_flux2_text_mistral`,
  `IK_PARITY_FLUX2_TEXT_MISTRAL`. `sliding_window` is null in the release and the oracle sets it so;
  MistralConfig's own default would apply a sliding mask the release does not.

  **`NFKMLXFlux2` runs [klein] END TO END** from a release directory: `NFKMLXFlux2Pipeline` chains
  the scheduler, the transformer and the codec, and the facade adds the prompt path. The prompt runs
  through the release's own `chat_template.jinja` rather than a reimplementation, because at
  `enable_thinking=False` a Qwen3 template appends an EMPTY think block after the assistant header —
  18 ids for "a red fox in the snow" where a bare prompt is 6. Rendered text and token ids are exact
  on three prompts, measured against the ungated klein-4B tokenizer (`run_reference.py flux2_prompt
  --checkpoint <tokenizer dir>`). The schedule is `NFKMLXFlowMatchConfiguration.flux2`, whose
  EMPIRICAL shift depends on the step count as well as the sequence length and replaces the
  `base_shift`/`max_shift` the released scheduler config still carries; above 4300 tokens the
  200-step line is used alone and the step count drops out. The `@objc` surface is the facade:
  `flux2WithDirectoryURL:error:` then `imageForPrompt:negativePrompt:width:height:seed:error:`.

  **Measured on the released weights.** Every FLUX.2 figure above is a tiny random configuration,
  and a structural match proves only that 169 tensors load at the right shapes. klein 4B is 3.88B and
  ungated, so each stage is also measured on the shipped checkpoint:

  - Transformer (`run_reference.py flux2_real`, `flux2_real_f32`): velocity 0.99999999990117 at
    float32 and 0.99892858 at the released bfloat16. The bfloat16 figure is 60 times further from 1
    than FLUX.1 [schnell]'s 0.99998, on a shallower network, so it could not be waved through as
    noise. The reference answers it: its own bfloat16 output agrees with its own float32 output only
    to 0.99919. That is this architecture's precision floor on real weights, and the float32 run is
    what separates the floor from a defect. klein 4B is 15.5 GB at float32, which this machine holds;
    FLUX.1 at 12B never could, so its released figure is bfloat16 alone.
  - Autoencoder and codec (`flux2_vae_real`): latent 0.9999999999986, packed tokens
    0.9999999999986, decode 0.9999999999887, through `loadVAEWeights` and
    `NFKMLXFlux2LatentCodec.codec(fromReleaseDirectory:)`, so the released BatchNorm statistics are
    read the way the pipeline reads them.
  - Prompt to conditioning (`flux2_text_real`): 0.99999999995 and 0.9999999998 on two prompts, from
    the prompt STRING through `NFKMLXFlux2.encode(prompt:)`, against the reference pipeline's own
    `_get_qwen3_prompt_embeds`. Token ids are exact and the pad id is 151643. The release's encoder is
    a `Qwen3ForCausalLM` that is NOT byte-identical to `Qwen/Qwen3-4B` (two shards against three, no
    hash in common), so the package's Qwen3-4B measurement could not be borrowed for it.

  The base 9B release is measured the same way where it fits. Whole, at its released bfloat16, the
  transformer reads 0.99784 (`flux2_real` against `IK_VAL_FLUX2_KLEIN_BASE_9B`). Float32 is 36 GB and
  does not fit, so `run_reference.py flux2_real_truncated` cuts the release to its first two double and
  two single blocks and reads only those tensors. The cut keeps everything the 9B geometry adds (the
  4096 width, 32 heads, the 12288-wide text projection, the model's modulation and output heads) and
  drops only repeated depth. At float32 the cut reads 0.9999999999994. The same cut measures the
  precision gap directly: the reference's own bfloat16 against its float32 is 0.99999024, this port's
  bfloat16 against the reference's float32 is 0.99999931, closer than the reference's own, and the two
  bfloat16 implementations agree to 0.99999039, the size of the reference's own gap. So the whole-depth
  0.99784 is bfloat16 accumulation over 32 blocks. That the floor reaches 0.99784 at full depth is
  inferred, not measured: the float32 run that would measure it does not fit. The base 9B's VAE is
  byte-identical to klein 4B's.

  The base 9B's text encoder is a Qwen3-8B, 15.3 GB as released and 30.5 GB at float32. From the
  prompt string at the released bfloat16, whole, the conditioning reads 0.99998016 and 0.99997714
  (`flux2_text_real_bf16`, `IK_PARITY_FLUX2_TEXT_9B`). Its width is 12288, three hidden states of
  4096. `flux2_text_real_truncated` cuts the encoder to 28 layers for float32: the conditioning reads
  hidden states 9, 18 and 27 and nothing past them, and the cut is 28 rather than 27 because the last
  entry of the reference's hidden-state tuple is taken after the final norm. The installed
  transformers validates that `layer_types` has one entry a layer, so the cut shortens both
  (`_qwen3_cut_config`); changing `num_hidden_layers` alone raises. At float32 the cut reads
  0.9999999999965 and 0.9999999999971 (`IK_PARITY_FLUX2_TEXT_9B_TRUNCATED`). The port's side loads
  through the shipped trim (`NFKMLXFlux2.encoderLoad`): 27 layers, the last state before the final norm.
  Since the cut computes
  the whole conditioning, that is the full measurement, not an inference from depth. The reference's
  own bfloat16 against its float32 is 0.99993 on both prompts, a larger gap than this port's
  bfloat16 shows.

  The release lives at `/Volumes/InferKit Models/InferKit/validation/flux2-klein-4b` (transformer, VAE,
  text encoder, tokenizer; 15 GB) under `IK_VAL_FLUX2_KLEIN_4B`, `IK_VAL_FLUX2_KLEIN_4B_VAE` and
  `IK_VAL_FLUX2_KLEIN_4B_ROOT`.

  **Image-to-image and editing** ship with it. FLUX.2 conditions on a reference image by encoding it
  through the same codec, APPENDING its tokens to the generated image's sequence, and keeping only
  the generated tokens from what the transformer returns. What separates them is the TIME axis: the
  generated latent sits at `t = 0` and reference `N` at `t = 10 · (N + 1)`
  (`referenceImageIds(height:width:index:scale:)`). Without the offset a reference patch and a
  generated patch at the same row and column would carry the same rotary position. This is what the
  fourth rope axis is for; the first separates images and the fourth numbers text tokens.

  A reference is prepared as `Flux2KleinPipeline` prepares it: one larger than 1024² in area is
  reduced to that area with Lanczos (`int(side · scale)`, through `NFKMLXPILResample`), and each side is
  then center-cropped down to a multiple of 16 without resampling again
  (`NFKMLXFlux2.referenceGeometry`, `referencePixels`). With no requested size the output takes the
  first reference's prepared size, else 1024 × 1024 (`outputSize(width:height:references:)`).

  Objective-C reaches image-to-image through `imageForPrompt:negativePrompt:references:width:height:seed:error:`,
  whose references are an `NSArray` of `CGImage` or `MTLTexture`, passed from Objective-C as
  `(__bridge id)image`. `[CGImage]` cannot be the Swift type: it compiles, and the generated header
  declares `NSArray<CGImageRef>`, which is not Objective-C, because a Core Foundation type is not an
  object type. The header is where that shows, not the Swift build.

  **Inpainting** is `NFKMLXFlux2Pipeline.inpaint` and, at the facade, `inpaint(prompt:image:mask:…)` and
  `inpaintImage:mask:prompt:negativePrompt:strength:seed:error:`, against diffusers'
  `Flux2KleinInpaintPipeline`. The source image conditions the generation twice. Its whitened latent
  is the first reference, at time coordinate 10, as in editing. It is also the starting point: the
  loop starts `int(steps - steps * strength)` steps in, from the image noised to that sigma, and after
  each Euler step the kept region is overwritten with the image noised to the NEXT sigma, with the
  noise drawn once at the start; the last step blends with the clean image. diffusers'
  `scale_noise` picks that sigma by INDEX (`begin_index` before the loop, `step_index` after a step),
  not by the timestep value it is handed. The mask is binarized at one half at full resolution and
  resampled bilinearly (`align_corners=false`) to the packed grid, so a mask edge that falls between
  packing cells blends at 0.25 or 0.5; `NFKMLXResample.resizeBilinear` is PyTorch's resampling. The
  facade reads a CGImage mask as luminance with PIL's `L` weights.

  `strength` is a `Double`, and the reason is measured rather than argued. The start step is
  computed in double precision, and a single-precision strength widens to a different product: at
  the pipeline's own defaults of 50 steps and 0.8 the reference starts at step 10, where 0.8 as a
  `Float` (0.80000001) starts at step 9. Over step counts 4 to 50 and strengths 0.01 to 0.99, 78
  pairs start differently. (10, 0.7) is not one of them: `10 * 0.7` rounds to exactly 7.0.

  Parity against the reference's own `__call__` at 50 steps and 0.8 (`run_reference.py
  flux2_inpaint`, a tiny random transformer and autoencoder): distilled 0.9999999999999998 and guided
  1.0000000000000007 over 40 steps, the packed mask exact, fractional edge cells included.

  **The reference cache (FLUX.2 [klein] 9B KV)** is `NFKMLXFlux2TransformerNet.extractingReferences`,
  a cached `callAsFunction(…referenceCache:)`, `NFKMLXFlux2ReferenceCache`, and
  `NFKMLXFlux2Pipeline.generateCachingReferences`, against diffusers' `Flux2KVAttnProcessor`,
  `Flux2KVParallelSelfAttnProcessor` and `Flux2KleinKVPipeline`. On the first step the reference tokens
  LEAD the image stream, the reverse of the order ordinary conditioning appends them in. Three things
  change for them. They take the modulation of a fixed timestep, 0 by default, spliced in per position
  (`flux2BlendedModulation`, the reference's `_blend_mod_params`): in the image stream of a double block,
  and between the text and the generated tokens in the joined single stream. They attend only to one
  another while the text and generated tokens attend to everything. And their post-rotary keys and
  values are cached per layer and dropped from the output. Every later step runs the generated tokens
  alone with the cached keys and values spliced between the text and the image. The standard path is
  untouched: the new arguments default to `.none`, which makes the same attention call as before, and
  the tiny transformer's seams read the same figures to the digit.

  That makes it a different function from ordinary conditioning over the same weights, which is why
  `FLUX.2-klein-9b-kv` is a separately trained release whose tensors are the base 9B's to the name and
  shape. Nothing in its files says so: `model_index.json` names the plain `Flux2KleinPipeline`, so
  the facade cannot detect it and takes `cachesReferences` from the caller. The reference pipeline
  has no guidance and defaults to 4 steps, which both registration paths set through
  `NFKMLXCatalogImage.releaseSampling(named:)`, whatever the release's `model_index.json` says.

  Defaults follow `is_distilled` in `model_index.json`: a distilled release (klein 4B, 9B) runs 4 steps
  at guidance 1, a base release 50 at 4 (`releaseSteps(isDistilled:)`, `releaseGuidance(isDistilled:)`),
  as each card states. The catalog rows and registrations carry the same pairs per release.

  The parity oracle draws its random weights at scale 0.4 rather than the harness's usual 0.05, and
  that choice is load-bearing. At 0.05 the modulation and the attention pattern barely move the
  output: the reference cache and ordinary conditioning agree to 1e-12, and a port of the wrong
  mechanism would have passed. At 0.4 they sit at 0.9119, and the port reads 0.9999999999998865
  extracting, 0.9999999999999287 cached, the cached keys and values of the first double and single
  layer at or above 0.99999999999996, and the reference pipeline's 4-step image at 0.9999999999999968
  (`run_reference.py flux2_kv`, `IK_PARITY_FLUX2_KV`). The test asserts the separation as well as the
  agreement. The pipeline refuses a reference image under 64 pixels on a side.

  On the released `FLUX.2-klein-9b-kv` weights (`flux2_kv_real`, `IK_VAL_FLUX2_KLEIN_9B_KV`), at
  bfloat16, whole: extracting 0.99945543 and cached 0.99971902, where ordinary conditioning on the same
  tokens sits at 0.93298, so the released weights separate the mechanisms as the scale-0.4 oracle
  does. Float32 is 36 GB, so `flux2_kv_real_truncated` cuts the release to two double and two single
  blocks as the base 9B's cut does: extracting 0.9999999999994421, cached 0.9999999999993744. At that
  depth ordinary conditioning sits at 0.99984, which the float32 agreement still separates by nine
  orders of magnitude. The reference's own bfloat16 against its float32 on the cut is 0.99998892
  extracting and 0.99999071 cached; the whole-depth floor is not measured, for the same reason as the
  base 9B's.

  **Staged loading.** The text encoder runs once per image and the transformer on every step, so the
  two never need to be loaded together, and `NFKMLXFlux2` holds them as `NFKMLXResidency` says, the
  residency every staged model here shares (`mlx-companion.md`, "Staged models"). A resident release
  loads both at construction and keeps them. A staged one loads nothing up front; for each image it
  loads the encoder, encodes the prompt and, where the release guides, the negative prompt in the same
  load, releases the encoder, then loads the transformer. `.automatic` asks `NFKMLXFlux2.plan`, which
  adds a choice Music 3 does not have, the encoder's precision:

  - a resident placement where one is known to fit, preferring a float32 encoder and falling back to
    the stored precision, which is diffusers' own default of a bfloat16 pipeline;
  - otherwise a staged placement, with a float32 encoder where the encoder alone is known to fit it.

  On a 32 GB machine (25 GiB recommended, a 21.25 GiB budget) klein 4B is resident with a bfloat16
  encoder: at float32 the encoder and transformer need 26.4 GiB with the reserve, which the facade
  used to hold anyway. Klein 9B is staged, its encoder as stored, and its 17.07 GiB transformer stage
  lands 0.18 GiB inside the budget. A machine that reports no budget is staged with its encoder as
  stored. A staged and a resident facade over the same weights produce the same image to the bit
  (`testFlux2StagingReleasesEachStageAndChangesNothing`). On the released base 9B the facade plans
  itself staged with its encoder as stored and makes a 256x256 image in 2 guided steps in 134 s, both
  loads included (`testFlux2Klein9BRunsEndToEndThroughTheFacadeOnReleasedWeights`), on the 32 GB
  machine that cannot hold the encoder and transformer at once.

  **Layer streaming.** `NFKMLXFlux2.plan(directoryURL:configuration:heldBesideTransformer:residency:budget:)`
  weighs each stage with its layers: the Qwen3 encoder's decoder layers, and the transformer's blocks of
  both stacks under one stream index, the double blocks first, named as FLUX.1 names them. Where a stage
  does not fit on its own, `.automatic` and `.streamed` stage the release, and that stage holds its first
  layers that fit and reads the others from the release on every pass. `.resident` and `.staged` hold
  each stage whole and are refused where a stage is known not to fit. A streamed encoder runs as stored;
  the float32 widening needs the whole encoder to fit. Held adapters count beside the transformer, and a
  streamed block keeps its detours resident. The encoder reads the release's `lm_head` into its decoder,
  so the stream plans it as a fixed tensor. The facade reports `streamedLayerCount`,
  `streamedTextEncoderLayerCount`, and their bytes per pass; a registry load that streams reports the
  streamed residency, and a failed read throws after the encoding or the image that met it.

  `NFKMLXFlux2StreamingTests` holds the streamed paths to the held ones bit for bit on random releases:
  the transformer across both stacks at float32 and bfloat16, through the 9B KV reference cache's
  extracting pass, its cached step, and every cached key and value, with a diffusers adapter at two
  strengths, and the Qwen3 encoder streaming one, four, and all six layers. The planner tests stream each
  stage past the layers a budget holds beside it. On released klein 4B, a budget that holds about half
  of each stage's layers draws the staged facade's 256x256 image to the bit
  (`testKlein4BDrawsThroughBothStreamedStagesWhatItDrawsThroughHeldOnes`).

  The memory tiers move as the catalog plans them: klein 9B, base 9B, and 9B KV fit a 32 GB Mac
  streamed at an 18.26 GB peak, where each was refused; klein 4B and base 4B fit 24 GB streamed at
  10.23 GB. 8 and 16 GB stay refused: the measured 8.4 GB load overhead leaves no room beside a stage's
  streamed minimum.

  **The encoder loads to its deepest read layer.** The conditioning reads the Qwen3 states after layers 9,
  18, and 27 of 36, and a state depends only on the layers before it, so
  `NFKMLXFlux2.encoderLoad(directory:configuration:layers:)` builds the decoder 27 layers deep with no
  output projection and reads only those layers, the embedding, and the final norm. The last state
  built takes no final norm (`NFKMLXFlux2TextEncoder.normalizesLastState`), as the reference's
  `hidden_states[27]` of the 36-layer model takes none. The trim leaves 9 layers and `lm_head` in the
  release for every klein encoder; a quantized or mixture-of-experts encoder, or a conditioning that
  reads the last layer, loads whole. The plan weighs the encoder stage by the trimmed tensors, and the
  catalog does too: `measure.py` records each directory's `lm_head` bytes (`headBytes`), and the flux2
  profile's `readLayerCounts: ["text_encoder": 27]` drops the unread layers and the head from that
  stage's facts. klein 9B's encoder stage drops from 16.39 GB to 11.67 GB (9 layers of 385.9 MB and a
  1.24 GB `lm_head`), its resident peak from 43.15 GB to 38.43 GB, its 32 GB streamed peak from 18.26 GB
  to 18.18 GB, and its streamed minimum from 11.70 GB to 11.06 GB, which still refuses 24 GB. klein 4B
  ties its head, so the trim leaves its 9 layers: its 32 GB staged peak drops from 16.49 GB to 16.36 GB.
  `NFKMLXFlux2EncoderTrimTests` holds the trimmed encoder to the whole one bit for bit
  on a random release, held and streaming none, two, and all four of its layers, at the checkpoint's
  types and at float32, and on released klein 4B
  (`testKlein4BsTrimmedEncoderEncodesAPromptAsTheWholeOneDoes`); a control that normalizes the last
  state differs.

  **Guidance follows the reference's rule.** Both klein pipelines guide where
  `guidance_scale > 1 and not is_distilled`, against an empty negative prompt when none is given.
  `is_distilled` comes from the release's `model_index.json` (klein 4B: true; the base releases: absent,
  so false). The facade had guided only when a caller passed a negative prompt, which left the base
  releases unguided by default and let a negative prompt turn guidance ON for the distilled release,
  where the reference ignores it. `NFKMLXFlux2.isDistilled` is read at load, and the rule is
  `NFKMLXFlux2.guides(isDistilled:guidance:)`.

  **The other releases.** FLUX.2 [klein] BASE 4B is ungated and geometrically identical to klein 4B,
  so it reads the same `.klein4B` preset — 169 tensors, which is the first check that the declared
  geometry describes the architecture rather than having been fitted to one checkpoint. FLUX.2's
  SMALL DECODER is ungated and is the first ASYMMETRIC autoencoder here: `decoder_block_out_channels`
  [96, 192, 384, 384] against the encoder's [128, 256, 512, 512], which `NFKMLXSDVAEConfiguration`
  now carries as `decoderBlockChannels` (nil mirrors the encoder, as every earlier release does).
  Preset `.flux2SmallDecoder`, 248 tensors plus the 3 `bn` buffers.

  **What is NOT measured, and why.** FLUX.2 [dev]'s text front end is built and measured, and its
  transformer geometry is pinned by the parameter total. The 9B releases are measured on their weights:
  the base 9B's transformer and text encoder, and `klein-9b-kv`'s transformer, whose tensors are the
  base 9B's to the name and shape (an identical config, 233 tensors). `.klein9B` covers the distilled
  klein 9B through the base 9B, whose config names the klein-9b conversion as its `_name_or_path`.
  The distilled klein 9B (`92196c8e`, 34.7 GB) and FLUX.2 [dev] (`26afe3a7`, 112.9 GB, diffusers
  folders only) are in the model store under `InferKit/validation/flux2-klein-9b` and
  `InferKit/validation/flux2-dev`,
  and neither has been run: [dev]'s transformer is 60 GB at bfloat16, larger than a 32 GB machine
  loads whole. Customization is offline-only on the same
  grounds as FLUX.1 and SDXL. The catalog measures the klein 9B at `1498bcb8`, the base 9B at `8e4154e4`,
  and `klein-9b-kv` at `6c882f3f`, Black Forest Labs' commits of 2026-11-19, which change `README.md` and
  no file the download fetches (`92196c8e`, `32773329`, and `a6dfb36e` before them).

- `NFKMLXFlux3TransformerNet` — the FLUX 3 Image Klein transformer (`Flux3Transformer2DModel`, Black
  Forest Labs, 5.55B), and `NFKMLXFlux3`, which runs the release end to end. Three token modes share one
  sequence: the noisy image tokens, the clean reference-image tokens, and the text. Each mode first runs its
  own stack of mode blocks (`mode_blocks.image`, `mode_blocks.image_cond`, `txt_mode_blocks`), which attend
  within that mode only. The modes then join as `[text, image, references]` for the single blocks, and only
  the image tokens reach the output layers. Every block is one parallel block: a modulated LayerNorm feeds a
  self-attention and a SwiGLU feed-forward, and one gate scales their sum. The modulation is per token: the
  image tokens take the flow timestep, and the text and reference tokens take timestep 0. Each mode has two
  modulation heads, one for its mode blocks and one for the single blocks. The distilled release is a flow
  map: `target_timestep_embedder` embeds the timestep the step lands on and adds it to every mode's
  embedding, so it samples in 16 steps without guidance. The base release omits `flow_map` and samples 50
  steps under classifier-free guidance at 3.5. The image ids scale rows and columns by `image_rope_scale`
  0.5, and each reference takes its own index on the fourth axis.

  The query/key norms and the rotary run in float32 at every precision. The release lists `norm_q` and
  `norm_k` under `_keep_in_fp32_modules`, and the attention processor widens the queries and keys before the
  norm, so a bfloat16 norm weight already runs in float32 arithmetic. A bf16 oracle cast with `.to()` warns
  about those modules and still records the same bytes as one that keeps them at float32
  (`flux3_bf16`, sha256 5a6d167b). Held to that record, the bf16 transformer is bit-exact with and without the
  references.

  Reference parity against diffusers at a tiny random configuration: velocity 0.9999999999999954 with two
  references, 0.9999999999999933 without them, and the CFG base built from the same weights
  0.9999999999999931. Oracle `run_flux3`, `IK_PARITY_FLUX3`. On the released weights at bfloat16, whole: the
  distilled transformer 0.99978829 and the base 0.99950256 (`flux3_real`, `flux3_base_real`). The
  distilled transformer cut to two blocks of each mode and two single blocks reads 0.99999999999722 at
  float32. At bfloat16 the cut reads 0.99999487 against the reference's bfloat16 and 0.99994438 against its
  float32, where the reference's own bfloat16 reads 0.99994218 (`flux3_real_truncated`).

  **The text conditioning.** `NFKMLXFlux3TextEncoder` reads a Qwen3-VL 4B decoder (`NFKMLXQwen3VL`) at
  layers 4, 8, …, 32 and stacks them per token into the 20480-wide `joint_attention_dim`. The prompt runs
  through the release's own chat template, pads on the right to a multiple of 80 (8192 tokens at most), and
  the pads take position id 1. The pad positions reach the transformer, so their ids are load-bearing: at
  their default ids the tiny control falls to 0.9999999977. Tiny conditioning 1.0000000000000009
  (`flux3_text`). On the released encoder, against the diffusers trainer's `get_qwen3vl_prompt_embeds`, two
  prompts of 14 and 48 tokens read 0.99999999999986 at float32 and 0.99998598 at bfloat16 at the lowest
  (`flux3_text_real`).

  **The autoencoder and the schedule.** The autoencoder is FLUX.2's architecture (`NFKMLXSDAutoencoder`
  `.flux2` with `NFKMLXFlux2LatentCodec`), stored at float32 in this release, so its file is not FLUX.2's.
  Released latent 0.99999999999844 and decode 0.99999999998723 (`flux2_vae_real` on the FLUX 3 `vae/`). The
  schedule is a static shift at α 6.93 (`NFKMLXFlux3Pipeline.schedule(steps:alpha:)`), exact against the
  reference at 4 and 16 steps and within 2.4e-7 at 50 (`flux3_scheduler`).

  **Layout and the prompt upsampler.** A request carries up to ten reference images (`NFKInputImages`) and
  boxes (`NFKMLXFlux3Box`, `NFKMLXFlux3ParameterKey.boxes`, as box values or JSON rows); the prompt is
  followed by the box table the transformer reads. The prompt upsampler `flux-3-image-klein-pup` is a
  Qwen3.5-9B behind the `@objc` protocol `NFKMLXFlux3PromptUpsampler` (`NFKMLXFlux3PromptUpsampling`). It
  stops at `<|im_end|>` and `<|endoftext|>`, as BFL's `pup.py` does, and releases its weights before the
  transformer loads. An edit (`i2i`, `i2i_bbox`) reads its references through the release's vision tower
  (`qwen3_5_vision`: Qwen3-VL's tower, 27 blocks, without the deepstack mergers, at the release's bfloat16).
  Each reference is prepared as diffusers' `prepare_reference` prepares it: composited over white, resized
  with PIL's Lanczos (`NFKMLXPILResample`) to sides of a multiple of 32 under 1024², 724², or 512² for one,
  two, or three to ten references, and round-tripped through a JPEG at quality 92. The JPEG runs through
  ImageIO, whose encoder is not PIL's. The user turn is the images and then the release's `I2I_SCAFFOLD`
  around the request. The tower's merged features take the `<|image_pad|>` tokens' places, the prompt turns
  by Qwen3.5's interleaved M-RoPE (`mrope_section` [11, 11, 10] over the 64 rotated channels), and the
  generated tokens turn at their index plus the prompt's `rope_deltas` (`NFKMLXHybridCache.ropeDelta`).
  The edit decodes greedily without the text-to-image presence penalty. The released 256-pixel distilled run
  and released upsampler captions are checked in `NFKMLXFlux3ReleaseTests`; the edit's seams are held to
  `run_reference.py flux3_pup_i2i` (`IK_PARITY_FLUX3_PUP_I2I`).

  **The tower's bar.** `run_reference.py flux3_pup_tower` (`IK_PARITY_FLUX3_PUP_TOWER`) records every block,
  the merger's steps, and the reference's own spread. Each block fed the reference's input matches it to 1 or 2
  bfloat16 ulps, and block 0 on the reference's entry scores 0.99999920. The 27-block bfloat16 chain amplifies
  one rounding at the entry: token 65 cancels at block 26 (norm 199 against a median of 3399), and its channel
  514 ranges from 152 to 1360 across draws. The reference's float32 entry, perturbed by its own bfloat16 entry
  drift (rms 0.001105) over 16 draws (`faithful_entry_merged`), gives merged features 0.99197 to 0.99925
  against its float32 (median 0.99830). Its unperturbed run, 0.99941, lies above every draw. The port's
  merged features score 0.99562 against the float32 truth. The tower and edit tests hold that cosine to the
  least draw, truncated to five places (the user's decision, 2026-12-17).

  **Runtime.** `NFKMLXResidency` stages the release: the text encoder loads, encodes, and is released before
  the transformer loads. Both releases take held adapters (`backendWithDirectoryURL:residency:adapterURLs:strengths:error:`).
  The transformer takes the precision option (`.checkpoint` or `.float32`) and packs its linear layers to 2 to 8
  bits as they are read (`flux3WithDirectoryURL:residency:precision:quantizationBits:error:`, the
  `quantizationBits` option), so the stored bfloat16 is never held whole. A packed layer is MLX's affine group-64
  `QuantizedLinear`; on a tiny transformer it equals one quantized after loading exactly. On the released transformer
  (`testTheReleasedTransformerStreamsAndPacks`, oracle `flux3_real_packed`, `IK_PARITY_FLUX3_REAL_PACKED`) the
  reference packs the same 273 layers through a copy of MLX's Metal `affine_quantize` (ties round away from zero,
  the group maximum clamps at 0), and a packed layer's read-back weights equal the reference's exactly. Measured:
  unpacked 0.99978829 (the reference's bfloat16 floor 0.99898975); 8-bit 0.99966152 against the reference's 8-bit
  (floor 0.99891041); 4-bit 0.99806035 against the reference's 4-bit (floor 0.99786262). Against the unpacked
  reference, 8-bit reads 0.99899011 and 4-bit 0.95947965. Under
  `NFKMLXResidency.streamed` the transformer streams its blocks in pass order (text, image, and reference mode
  blocks, then the single blocks) and the text encoder streams its decoder layers. A streamed transformer
  computes the held one's velocity exactly on the released weights. The 256-pixel distilled run streams 32 blocks
  at 7.85 GB a pass and 17 encoder layers. A packed transformer is not streamed. The text encoder reads only its
  first 32 of 36 layers (the deepest the conditioning reads) and no output projection; that trimmed encoder
  encodes exactly what the whole encoder encodes. The loader reads one release layout, so it lists no
  `modelTypes` (`model-resolver.md`).

  **Customization (LoRA).** The base release fine-tunes as diffusers' `train_dreambooth_lora_flux3_klein.py`
  does: rank-4 adapters (alpha 4, Gaussian down projections, zero up projections) on `to_q`, `to_k`, `to_v`,
  `to_out.0`, `ff.linear_in`, and `ff.linear_out` of every block; a sigma drawn by a uniform index into the
  scheduler's table at shift 6.93; the sigma as the timestep; the velocity `noise − clean` under the mean
  squared error; AdamW at 1e-4 with weight decay 1e-4 and the gradient norm clipped to 1
  (`NFKMLXFlux3.fineTune`, through `NFKMLXFineTune.run`). `saveAdapters(of:to:)` writes the trainer's
  `save_lora_weights` layout with its `lora_adapter_metadata`. The distilled release is a flow map, which the
  trainer does not train, so `fineTune` refuses it. Objective parity against the trainer's own functions:
  `run_reference.py flux3_lora`, `IK_PARITY_FLUX3_LORA`: prediction 0.9999999999999928, loss 4.5289316 against
  4.5289316, lowest adapter gradient 0.999999999999482, the saved file reloaded to 0.9999999999999928. A step on
  the released base transformer (`testFlux3LoRAStepsOnReleasedWeights`, rank 4, 160 text tokens, block recompute
  on): at bfloat16, 512 pixels peak 13.75 GB at 10.1 s a step and 1024 pixels peak 16.75 GB at 45.8 s, with
  10,039,296 trainable parameters. Over a 4-bit base packed as it is read (QLoRA, built at a 3.36 GB peak), 512
  pixels peak 5.02 GB at 10.5 s and 1024 pixels 8.33 GB at 51.9 s. The 4-bit adapters leave the attention's
  operands in bfloat16, whose training attention takes `NFKMLXBlockedAttention`'s backward with the
  reference-rounding forward (`mlx-training.md`, "A long attention trains in query blocks"); differentiated
  directly, that forward held every key block's float32 scores and the 1024-pixel step passed 37.9 GB.

- `NFKMLXSD3Pipeline` / `NFKMLXFluxPipeline` — the SD3 and FLUX text-to-image pipeline glue, chaining
  the transformer (denoised over the rectified-flow schedule) and the autoencoder. The caller supplies
  the joint text embedding and the pooled projection (SD3: T5 + the two CLIP sequences on the sequence
  axis, the two CLIP pooled on the channel axis; FLUX: T5 sequence + CLIP-L pooled), as the SD pipeline
  takes a text context. The autoencoder is the shared `NFKMLXSDAutoencoder`: SD3's VAE keeps the
  quant convolutions (`scaling` 1.5305, `shift` 0.0609), FLUX's drops them (`scaling` 0.3611, `shift`
  0.1159, the Z-Image `.flux` VAE). SD3 runs classifier-free guidance; FLUX takes the guidance embedding
  (`[dev]`) or none (`[schnell]`) with no CFG. FLUX packs the latent — each 2×2 spatial block folds
  into the channel axis (`pack` / `unpack`, round-tripped in a test), and `imageIds(height:width:)` is
  the `(0, row, col)` grid. Both step `sample + (σ_next − σ)·velocity` with no negation (Z-Image negated
  its convention). `NFKMLXFlowMatchScheduler` gained `.sd3` (static shift 3.0), `.flux` (dynamic shift),
  and `.fluxSchnell` (static shift 1.0). Validated by weight-free glue tests on matching tiny
  configurations; a sampled image is not bitwise-comparable, as with the other DiT pipelines.
  The sigma ramp under each preset was verified against diffusers on 2026-09-22 (0.31 and
  0.41.0.dev0 read the same): `pipeline_flux.py` and `pipeline_flux_controlnet.py` pass
  `sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)` to `set_timesteps`, so
  `.flux` and `.fluxSchnell` carry `rampEndsAtStepFraction`; `pipeline_stable_diffusion_3.py` and
  `pipeline_stable_diffusion_3_controlnet.py` pass `sigmas=None`, so `.sd3` stays on the scheduler's
  own default ramp. The two ramps differ at every sigma after the first and most at
  the last: FLUX [dev] at 4 steps over 4096 tokens ends on σ 0.5128 (pipeline ramp) against 0.0032
  (default ramp), [schnell] on 0.25 against 0.001, and at 28 steps the worst per-step gap is 0.10.
  The shipped presets ran on the default ramp until then. The same measurement caught a second
  fact about the default ramp: diffusers' scheduler shifts its 1000-entry sigma table at
  construction when `use_dynamic_shifting` is off, so `sigma_min` is the SHIFTED `1/1000` (0.002994
  at shift 3.0, 0.004980 at 5.0), and `set_timesteps` shifts the ramp built down to it a second
  time. SD3's last sigma is therefore 0.008929 (timestep 8.93), where the port's `1/1000` ramp end
  gave 0.002994 (timestep 2.99); `setTimesteps` now ends a static-shift default ramp at the shifted
  value. A dynamic-shift schedule (LTX, Z-Image) was never affected, its `sigma_min` is the raw
  `1/1000`. `NFKMLXFlowMatchSchedulerTests` holds
  diffusers' sigmas for `.flux` (20 steps at 1024 and 4096 tokens), `.fluxSchnell` (4 steps), and
  `.sd3` (20 steps), computed from the released scheduler configs (read from ungated mirrors; the
  `black-forest-labs` and `stabilityai` repos are gated and the local token is not on their lists).
- `NFKMLXFlux` / `NFKMLXFluxTextEncoder` — the end-to-end FLUX.1 text-to-image path (a prompt string in,
  an image out), the shipping layer over the transformer, the sampler, and the autoencoder. `NFKMLXFlux`
  assembles the whole model from a diffusers release directory (`transformer/`, `vae/`, `text_encoder/`,
  `text_encoder_2/`, `tokenizer/`, `tokenizer_2/`) and `image(forPrompt:width:height:seed:)` runs the text
  encoding, the flow-match sampler, and the decode; `@objc` reaches it through `fluxWithDirectoryURL:` and
  `imageForPrompt:width:height:seed:error:`. A side off a multiple of 16 is floored to one, as the
  reference's `2 · (side // 16)` latent cells do; a side under 16 is refused. A release that embeds
  guidance ([dev]) defaults to 28 steps under the resolution-dependent shift, [schnell] to 4 under its
  static shift (`releaseSteps(embedsGuidance:)`, `releaseSchedule(embedsGuidance:)`); a schedule passed
  to the factory wins. `NFKMLXFluxTextEncoder` is the text front end split out so it
  loads without the 24 GB transformer: CLIP-L (`NFKMLXSDTextEncoderNet` at the SD1.5 geometry) for the
  pooled projection — the end-of-text token's hidden state after the final norm, no projection, read from
  the padded `tokens(for:contextLength:)` sequence, not the bare-prompt `encode` — and T5-XXL
  (`NFKMLXT5Encoder`) for the sequence, padded to 256 and encoded whole with no attention mask, the way
  diffusers' `FluxPipeline` does. The T5 tokenization is the shared SentencePiece unigram
  (`NFKMLXSentencePieceSegmenter`); FLUX's `tokenizer_2` ships only `tokenizer.json`, so the model reads a
  `spiece.model` (the equivalent `google/t5-v1_1-xxl` one), which the parity below confirms is identical.
  Reference parity against transformers' `CLIPTextModel` and `T5EncoderModel` on the released weights
  (`run_reference.py flux_text`, `IK_PARITY_FLUX_TEXT` / `IK_VAL_FLUX_SCHNELL_FULL`): CLIP-L pooled
  0.999969542751324, T5-XXL sequence 0.9995037142323825. A full generation loads the 24 GB transformer
  beside the encoders, past the working set of a 32 GB machine, so the whole-pipeline image is left to a
  machine that can hold it; the two halves — the text encoding above and the released transformer velocity
  — are each measured. A staged facade streams the transformer's blocks where the transformer and the
  autoencoder do not fit together (the transformer entry's "Streaming"), reports them in
  `streamedLayerCount` and `streamedBytesPerPass`, and throws a failed block read at the end of the image.
- `NFKMLXSD3ControlNetNet` / `NFKMLXSD3ControlNetPipeline` — the Stable Diffusion 3 ControlNet
  (`SD3ControlNetModel`, Stability AI / InstantX), a partial copy of the MMDiT that steers a generation
  with a spatial control image (Canny, depth, pose, blur, tile). It runs the first N joint blocks over
  the noisy latent plus a control latent and emits one zero-initialized residual per block; the base
  `NFKMLXSD3TransformerNet` adds them into its own non-`context_pre_only` blocks, strided over the
  residual list by the reference's `interval_control` (`blockControlnetHiddenStates`, threaded back into
  the base forward, nil for plain text-to-image so the base is byte-identical). The control latent is
  VAE-encoded and patch-embedded through a zero-initialized `pos_embed_input` that carries no positional
  table, then added to the noisy latent before the blocks. Two released shapes, both ported and
  configurable: the InstantX SD3-medium / SD3.5 ControlNets carry a `context_embedder` and reuse the
  full dual-stream `NFKSD3JointBlock` (all `context_pre_only=false`); Stability's official SD3.5-large 8B
  ControlNets (Blur, Canny, Depth) drop the position embedding and the context embedder and run
  single-stream `NFKSD3SingleBlock`s (`AdaLayerNormZero`, no qk-norm, no text stream) over image tokens
  the base transformer's `pos_embed` supplies (`usePosEmbed` / `useContextEmbedder`; `extraConditioningChannels`
  widens the control patch embed). Reference parity against diffusers at tiny random configurations
  (`run_reference.py sd3_controlnet` / `sd3_controlnet_single`, `IK_PARITY_SD3_CONTROLNET` /
  `_SINGLE`, the `ltx` oracle env): the dual-stream per-block residuals 0.9999999999999958 /
  0.9999999999999937 and the base transformer with them injected (a four-block base, two residuals, so
  the striding is exercised) 0.9999999999999859; the single-stream residuals 0.9999999999999984 /
  0.9999999999999982. `configuration(fromHuggingFace:)` reads `config.json` (a `joint_attention_dim`
  present selects the dual-stream shape). The pipeline runs the ControlNet once per CFG branch (its
  residuals depend on the text stream) and offsets each base pass by its own residuals. Only the 4-D
  patch-embed convolutions transpose to NHWC.
- `NFKMLXFluxControlNetNet` / `NFKMLXFluxControlNetPipeline` — the FLUX.1 ControlNet
  (`FluxControlNetModel`, Black Forest Labs / InstantX / Shakker-Labs), a partial copy of the FLUX
  transformer. It runs a few double-stream and single-stream blocks over the packed noisy latent plus a
  packed control latent (added through the zero-initialized `controlnet_x_embedder`) and emits a
  zero-initialized residual per block — a `controlnet_blocks` list for the double blocks and a
  `controlnet_single_blocks` list for the single. The base `NFKMLXFluxTransformerNet` adds each into its
  own two block stacks (`controlnetBlockSamples` / `controlnetSingleBlockSamples`), strided by the
  reference's **`ceil` interval** (distinct from SD3's non-ceil rule), nil by default so the base is
  byte-identical. The **union** variant (`numMode`) prepends a learned control-type embedding to the
  text sequence and one txt-id row, so one ControlNet serves several control types. The
  `input_hint_block` shape (`NFKFluxControlNetHintEmbedding`, the reference `ControlNetConditioningEmbedding`:
  a `conv_in`, three stride-2 downsampling stages over a `(16, 16, 16, 16)` channel pyramid, a zero-init
  `conv_out`, SiLU between every convolution) is built: instead of a packed VAE control latent it takes a
  Full-resolution control image `[B, C, H·8, W·8]`, downsamples it 8× to the packed grid, and flattens to
  the control tokens; `conditioningEmbeddingChannels` selects it, and the pipeline feeds the raw NCHW
  image rather than a VAE latent when it is present. Reference parity against diffusers end to end
  (`run_reference.py flux_controlnet` / `flux_controlnet_hint`, `IK_PARITY_FLUX_CONTROLNET` / `_HINT`,
  the `ltx` oracle env): the double-block residuals 0.9999999999999967, the single-block residuals
  0.9999999999999962 / 0.9999999999999942, and the base transformer with both injected (a three-block
  base, two residuals of each kind) 0.9999999999999251; the hint variant's residuals ≥ 0.9999999999999913
  and injected velocity 0.9999999999999771. FLUX has no CFG (the guidance embedding), so the ControlNet
  runs once per step. Only the `input_hint_block`'s 4-D convolutions transpose to NHWC.
  `NFKMLXFluxControlNetGenerator` holds the ControlNet whole beside the base transformer and streams the base's
  blocks as `NFKMLXFlux` does (the transformer entry's "Streaming"). The ControlNet's own blocks stay held, and
  the plan counts its 6.6 GB (Union-Pro) outside the streamed layers.

## End-to-end generators (Qwen-Image, Z-Image, SD3, LTX-Video, Wan)

`NFKMLXQwenImageGenerator`, `NFKMLXLTXVideoGenerator` and `NFKMLXWanVideoGenerator` are the release-
directory facades over the three pipelines, each two stages under `NFKMLXResidency` (text encoder; then
transformer and autoencoder). Each pipeline's GLUE is measured against the reference pipeline at a tiny
random geometry, with the models measured separately: `run_reference.py ltx_pipeline` (the `ltx` env,
diffusers 0.36) and `wan_pipeline` (the `wananimate` env, diffusers 0.40), keys `IK_PARITY_LTX_PIPELINE` /
`IK_PARITY_WAN_PIPELINE`,
tokenized through `IK_VAL_T5_TOKENIZER` (a FLUX.1 release's `tokenizer_2/`). The released components are
held by shape (`IK_SHAPES_ROOT`: `wan21-t2v-1.3b-*`, `wan22-ti2v-5b-*`, `ltx-video-*`), 0 missing /
unconsumed / mismatched across all seven. Qwen-Image ran end to end on its released weights, staged on
32 GB (a red fox in snow at 256×256, 4 steps, 29 s).

What the glue had wrong or lacked before the oracle, all invisible to a shape test:

- LTX's pipeline passes `linspace(1, 1/steps, steps)` as `sigmas` (diffusers 0.36), where the older
  `.ltxVideo` preset mirrors the scheduler's own default ramp. `.ltxVideoPipeline` is the pipeline's;
  `.ltxVideo` stays as the scheduler's, which its own test measures.
- LTX masks the caption's padding in cross-attention as an additive `(1 − mask)·−10000`; the T5 encode
  itself is unmasked. The rotary scale is `(8/frame_rate, 32, 32)`, not ones. The decode denormalizes
  by the VAE's `latents_mean`/`latents_std` BUFFERS (in the checkpoint) over `scaling_factor`.
- Wan runs umT5 WITH the attention mask (`(1 − mask)·float32.min` on the position bias), cuts the
  features at the prompt length, and zero-pads to 512; the transformer takes no mask. The decode is
  `latent · std + mean` with the config's std (the reference writes `latent / (1/std)`), and the flow
  shift is per release (3.0 for 2.1 1.3B, 5.0 for 2.2 5B).
- Wan 2.2 TI2V's `expand_timesteps` gives every token the same timestep in text-to-video; the
  reference's two forms differ by 1.9e-6, so the scalar timestep serves both.
- Wan 2.2 TI2V starts a clip from an image through the same `expand_timesteps`
  (`WanImageToVideoPipeline`, `NFKMLXWanVideoGenerator.startsFromImage`): the image is resized by PIL's
  Lanczos, encoded alone as one frame (`firstFrameLatent`), and replaces the latent's first frame before
  every step and after the last; the first frame's tokens read timestep 0 and the others `t`. The
  transformer takes the first frame's modulation from the timestep-0 embedding and selects it per token
  with `which`, which equals the reference's per-token embedding without a `[tokens, 6, inner]` table.
  diffusers ignores a last frame here; the generator refuses one. Measured (`run_reference.py
  wan_ti2v_pipeline --checkpoint <IK_VAL_T5_TOKENIZER>` → `IK_PARITY_WAN_TI2V_PIPELINE`, wananimate env, tiny umT5, transformer, and residual Wan 2.2 autoencoder, a 40 × 56
  picture to 9 frames of 32 × 48, four guided steps): resize byte-exact, first-frame latent
  0.9999999999999997, final latents 0.9999999999990189, clip 0.9999999999999506.
- Request defaults follow each release (2026-12-08, `NFKMLXWanReleaseDefaults`): TI2V-5B 121 frames of
  1280 × 704 at 50 steps and guidance 5, as Wan 2.2's `ti2v-5B` config and README run it; the 2.1
  releases 81 frames of 832 × 480. A request that names a frame count or a side keeps it. With a first
  frame and neither side named, TI2V-5B takes the official script's `best_output_size` at 1280 × 704's
  area on a 32-pixel grid and scales the picture to cover that size, cropping the center
  (`coveredImage`); a named size keeps diffusers' Lanczos stretch (`preparedImage`), which the
  `IK_PARITY_WAN_TI2V_PIPELINE` record measures through `generate`. Frames round down to `4k + 1` and
  sides to the patch grid (16, or 32 for TI2V-5B), which the catalog rows' help states.
- `prompt_clean` runs `ftfy.fix_text`. The TI2V oracle stubs it to identity and says so; its prompts are
  ASCII, which `fix_text` leaves as they are. The port cleans as `NFKMLXWanPromptCleaning` does.

`NFKMLXWanVideoGenerator.releasesTextEncoderAfterEncoding` (off by default) releases umT5 after the
encode and loads it again for the next clip; the transformer and autoencoder stay resident. The staging
test asserts two umT5 loads, one pipeline load, and identical clips. Measured on the 2.1 T2V 1.3B
release, two 17×480×832 clips (footprint peak / between clips / MLX cache after a clip):

- neither → 24.9 GB / 24.3 GB / 7.3 GB;
- `NFKMLXGPU.applyStandingLimits()` alone → 23.9 GB / 18.4 GB / 0.3 GB;
- the release alone → 24.4 GB / 24.4 GB / 18.3 GB;
- both → 17.8 GB / 6.4 GB / 0.3 GB, swap 6–7 GB against 12–13 GB.

Every clip's mean was identical. The release alone frees 10.8 GB of working memory (MLX active peak
23.8 → 17.8 GB) and MLX's cache takes it back; see `mlx-runtime-gotchas.md`.

umT5 streams its blocks where its stage does not fit whole, through the T5 stream FLUX.1's T5-XXL takes
(`NFKMLXT5Encoder.loadWeights(…streamed:)`): the stage's repeated layers are the blocks from 1 on, block 0,
the 256,384-token embedding, and the final norm stay held, and a streamed umT5 runs at bfloat16 (the widened
float32 stage holds whole or not at all). `streamedTextEncoderLayerCount` and `streamedTextEncoderBytesPerPass`
report the stream, and every encode checks it (`NFKWanTextStage.verifiedFeatures`). The loader is shared by
every `NFKMLXWanVideoGenerator` release, the A14B experts included. The catalog lists the streamed residency
for the three single-transformer releases and names umT5's block 0 held (`heldLayerCounts`), and the A14B
profile names `text_encoder` among its streamed stages. The measured `text_encoder` stage counts umT5-XXL's
24 blocks less block 0, 23 layers, as FLUX.1's T5-XXL stage does (`testEachWanExpertAndAnimateTransformerStreamsItsBlocks`).
In the memory tiers, Wan 2.1 T2V 1.3B and 14B and
Wan 2.2 TI2V 5B move from refused at 32 GB to streamed at an 18.31 GB peak, and Wan 2.2 T2V A14B and I2V
A14B move from refused at 16 and 24 GB to streamed at 5.19 and 10.20 GB. The 14B and 5B rows borrow the
1.3B release's measured 8.1 GB load overhead.

- `testAStreamedUmT5EncodesAndDrawsAsAHeldOne` streams four blocks of a six-block umT5 beside the T2V A14B
  test-dev's other components: the prompt and negative features and the six-step latents equal the held
  load's exactly.
- `testThePlanStreamsUmT5sBlocksWhereItsStageDoesNotFitWhole` plans the same release at the budget that holds
  block 1 beside the streamed minimum: blocks 2 to 5 stream at bfloat16, the experts stay whole, and the
  latents equal a held bfloat16 umT5's at the budget that holds the stage whole.

Z-Image (`NFKMLXZImageGenerator`, `run_reference.py z_image_pipeline` under the `flux3` env, diffusers
0.42.1; key `IK_PARITY_Z_IMAGE_PIPELINE_DIFFUSERS_042`, tokenizer `IK_VAL_QWEN3_4B`): glue exact to double-precision noise (prompt features 0.9999999999999991, final
latents 0.9999999999801, unguided 0.9999999999830, image 0.9999999999999868; the guided latents against the
unguided record are 0.99943 apart, the control the test asserts).
The record runs guidance 4, 0.5, and 0. A half-scale run is within 0.99999 of the unguided one, so the
test compares its guidance contribution, the half-scale latents minus the unguided ones: 0.999999998203. The earlier
diffusers 0.36.0 record (`IK_PARITY_Z_IMAGE_PIPELINE`) measured final latents 0.9999999999973 and image
0.9999999999999971. What the glue had wrong before the oracle:

- The `.zImage` preset used dynamic shifting (base 0.5, max 1.15). Both releases state
  `use_dynamic_shifting: false`, shift 3.0 (Turbo) and 6.0 (base). diffusers 0.42.1's pipeline passes
  `sigmas = linspace(1, 1/N, N)` in float32 (`get_default_z_image_sigmas`), which the scheduler shifts
  and ends with 0, so every step evaluates the transformer (`.zImage` and `.zImageTurbo` set
  `rampEndsAtStepFraction`). The pipeline still computes `mu` and passes it; the static scheduler
  ignores it.
- Guidance applies above a scale of 0 (`do_classifier_free_guidance`), with an empty negative prompt by
  default; the pipeline guided whenever a negative embedding was given. `cfg_normalization` and
  `cfg_truncation` default off and are not ported.
- The text step is `apply_chat_template(…, add_generation_prompt=True, enable_thinking=True)`, which adds
  nothing after `<|im_start|>assistant\n`; `hidden_states[-2]` is `layerStates` second to last (no final
  norm); the right-padded, masked batch is cut to each prompt's tokens, so the unpadded encode is equal.
- The text encoder ships as `Qwen3Model` in `model_index.json` but its shards carry `Qwen3ForCausalLM`'s
  `model.` keys and a tied head, so the ordinary language loader reads it.
- Each release's card sets its defaults: Turbo 8 steps at guidance 0, the base release 50 at 4 (its
  card gives 28 to 50 steps and guidance 3 to 5, and its example runs 50 at 4). Turbo's card says 9
  steps, "8 DiT forwards", written for diffusers 0.36, whose ramp ended at sigma 0 and made the ninth
  step move nothing. diffusers 0.42.1's own example runs 8, and its 8-step ramp equals the first 8
  sigmas of 0.36's 9-step one, so the images are the same. The factory tells the releases apart by the
  scheduler's shift, 3 for Turbo and 6 for the base (`NFKMLXZImageRelease.sampling`).
- The guidance gate and the sigma endpoints follow diffusers 0.42.1, the oracle's pin. diffusers 0.36.0
  guided only above a scale of 1 and set the scheduler's `sigma_min` to 0, so its ramp ended at sigma 0.
- Z-Image-Turbo's transformer shards are float32 (24.6 GB). The generator loads them at bfloat16 through
  `NFKMLXReleaseWeights.arrays(inDirectory:converting:)`, which evaluates in ~256 MB groups; the planner
  weighs the stage from the shard headers at bfloat16 (`NFKMLXZImageTransformerNet.footprint(directory:converting:)`),
  which equals `NFKMLXStageWeights.bytes(inDirectory:holding:)`.
- The transformer streams its 30 main `layers` (`NFKMLXZImageTransformerNet.loadWeights(into:from:dtype:streamed:)`,
  `layerStream`). The two refiners of each kind stay held with the embedders and the final layer, which keeps
  the stream's layer facts the ones `measure.py` records (the largest container, 30 layers, 361.8 MB each at
  bfloat16). The generator plans its pipeline stage with the main layers as the stage's layers
  (`NFKMLXZImageGenerator.plan(textEncoder:transformer:heldBeside:residency:budget:)`, the autoencoder and any
  adapters' detours held beside the transformer):
  `.automatic` streams where the transformer and the autoencoder do not fit whole, `.streamed` streams
  explicitly, and `.resident`, `.staged`, and `.paged` keep the held placement. A direct load plans with no
  load overhead, so a 32 GB Mac stages the release whole; a catalog load counts the variant's 7.9 GB
  overhead, which the transformer stage (12.5 GB) does not fit beside, and streams. The 32 GB tier reads
  `streamed 18273006533 fits` for Turbo and `streamed 18200212934 fits` for the base release, where both
  read `staged 20371136966 refused` before. `velocities(_:captions:t:)` runs a guided step's two
  predictions through each main layer in turn, each the value its own pass computes, so a streamed layer
  is read once per step. `streamedBytesPerPass` counts the layers as the release stores them, float32 for
  Turbo. The pipeline stops at the step that met a failed read, and the generator throws it. Held adapters
  work beside streamed main layers ("Held adapters beside streamed blocks" in the FLUX.1 entry). Measured on
  the released Turbo weights
  (`NFKMLXZImageStreamingTests`, `IK_VAL_Z_IMAGE_TURBO`): the streamed transformer against the held one,
  bit for bit with 20 of 30 main layers streamed (bf16, 14,472,826,880 bytes per pass, 76 s); the generator
  through 10 streamed layers, a 256 × 256 image in two guided passes in 69 s at 7,236,413,440 bytes per pass.

Stable Diffusion 3 (`NFKMLXSD3Generator`, `run_reference.py sd3_pipeline`, key `IK_PARITY_SD3_PIPELINE`,
tokenizers `IK_VAL_CLIP_TOKENIZER` (a FLUX.1 release's `tokenizer/`), `IK_VAL_CLIP_BANG_TOKENIZER` (the store's
`clip-bang-tokenizer/`, copied from SD 2.1's `tokenizer/`: the CLIP vocabulary padded with `!` as SD3's `tokenizer_2/`), `IK_VAL_T5_TOKENIZER`):
glue exact to double-precision noise. Notes:

- The joint sequence is `[77 + 256, 4096]`: CLIP-L's and bigG's penultimate states (`hidden_states[-2]`,
  no final norm) concatenated on channels, zero-padded to T5's width, then T5's unmasked sequence. The
  pooled projection is both towers' `text_embeds`, read at the first end marker (the max id, the
  reference's legacy `eos_token_id == 2` argmax).
- Guidance applies above a scale of 1 only, `uncond + g·(cond − uncond)`; the pipeline had guided
  whenever negatives were given. Skip-layer guidance defaults off and is not ported.
- The schedule is the scheduler's own ramp (the pipeline passes no `sigmas`), so a static shift is shifted
  twice at the end, which `.sd3` already mirrors; the reader builds the same configuration from
  `scheduler_config.json`.
- The oracle needed a text randomization scale of 0.5: at 0.1 the towers encode both prompts almost alike
  and the guided and unguided final latents agree to 1e-6, which no bar can tell apart. At 0.5 they are
  0.938 apart and the test asserts the separation.
- SD3's gated configs did not come back as JSON through `resolve` with this machine's token (2026-09-24),
  so the readers take every field from the release's own files rather than from presets.

The umT5 vocabulary is measured on its own: the release's 256k `spiece.model` through the port's
SentencePiece reader against the fast tokenizer the pipeline names (`run_reference.py umt5_tokenizer`,
`IK_VAL_UMT5_TOKENIZER` / `IK_PARITY_UMT5_TOKENIZER`), 9 of 9 prompts token-exact across Latin, CJK,
Cyrillic, accents, emoji, digits and runs of whitespace, padded and masked to 512. Both sides clean each
prompt as `prompt_clean` does; `ftfy.fix_text` brings the CJK prompt's fullwidth comma to `,`. Unmeasured against a
reference: LTX-Video and Wan end to end on released weights. The Wan 2.1 T2V 1.3B release runs end to end
(`testWanReleaseRunsEndToEnd`, 4 sampling steps; `IK_WAN21_E2E_STEPS=20` runs the release's 20). The
0.9.1+ LTX autoencoder's decode timestep is refused, not ported. `framesForPrompt:` returns `[Any]`: an
`@objc` `[CGImage]` exports as `NSArray<CGImageRef>`, which clang rejects in the generated header.

