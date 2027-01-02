<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: frame interpolation, optical flow, and video

- `NFKMLXRIFE` (`@objc`) — real frame interpolation: the released HDv3 IFNet in `MLXNN`, run through
  `NFKMLXTensorBackend` (two frames under keys `frame0`/`frame1` → the middle frame under
  `NFKOutputImage`). Three identical IFBlocks (11 input channels, width 90) run coarse-to-fine at scales
  4/2/1. Each block's trunk is four groups of two convolutions, each group added back to its own input
  (not one residual over eight), and flow and mask leave through separate heads (`conv1`/`conv2`), each
  two transposed convolutions undoing `conv0`'s ×4 stride. The net applies every block twice per scale:
  once as given and once with the frames swapped, the mask negated, and the flow halves exchanged,
  averaging the two, because the network is trained symmetric in its inputs. The bilinear backward warp
  is `grid_sample(align_corners=True, padding_mode='border')` built from `take` gather (MLX has no
  grid_sample); the per-scale resampling is bilinear, as the reference interpolates. `+register` under
  `rife`. `remapReferenceKey` strips the training wrapper's `module.` prefix, maps `blockN` → `blocks.N`,
  and names the `Sequential` entries of `conv0`/`convblock0…3` (convolution, PReLU) and the heads
  (`up1`, `prelu`, `up2`); the checkpoint's `block_tea` teacher is ignored as an extra key. Reference
  parity against the released HDv3 `flownet.pkl` (interpolated cosine 0.9999999999993, mean |difference|
  2.7e-7). A frame whose sides are not multiples of 32 is padded bottom and right with zeros, as the
  reference's `inference_img.py` pads (ECCV2022-RIFE at 5d8adbd); the needs-padding frame,
  `inputs/photo.jpg` at 200 × 200 padded to 224, measures 0.99999999999967. Warp, interpolate, remap,
  and round-trip tested. Weights: `huggingface.co/yow46228/RIFE`
  ships the checkpoint together with its own `IFNet_HDv3.py`, which pins the architecture.
  Support level 3 since 2026-11-27 ([removal-candidates.md](../removal-candidates.md)): the parity, raw
  checkpoint, and real-clip tests skip by default, and `IK_TEST_RETIRED=1` runs them. RIFE v4 covers the
  frame backend, the clip backend, and the video file path on its released weights.
  **Untrainable here** (ruled 2026-12-23): hzwer/ECCV2022-RIFE at 5d8adbd trains the paper's network
  (`model/IFNet.py`, `train.py`) and names HDv3 only in its inference scripts. The training archives
  hzwer/Practical-RIFE links are v4.12's and v4.15's. RIFE v4's recipe is the training path for frame
  interpolation.
- `NFKMLXRIFEv4` (`@objc`) — the third IFNet generation, a separate architecture from HDv3. Reference
  parity on the released `rife-flownet-4.13.2` weights (interpolated cosine 0.9999999999995, mean
  |difference| 2.3e-7). Four blocks instead of three (widths 192/128/96/64), a learned frame `encode`
  module (`Head`: three convolutions and a transposed one to eight feature channels) whose features are
  warped alongside the frames, `ResConv` trunk entries that scale their convolution by a learned
  per-channel `beta` before the residual add, an upsampling convolution emitting `4 × 6` channels that
  pixel-shuffles ×2, and a timestep channel that is what v4 adds: `interpolate(_:_:timestep:)` lands
  anywhere between the frames, not only the midpoint. The backend reads it as an `NSNumber` under
  `timestepKey` (`NFKParameterTimestep`), clamped to `0...1`, defaulting to 0.5; it is the first
  model on `NFKMLXTensorBackend`'s request-aware init. Its convolutions activate with a parameter-free
  leaky ReLU where HDv3 used a PReLU; that difference surfaced as exactly eight uncovered parameters,
  the coverage guard naming a structural mistake rather than a number going quietly wrong. `+register`
  under `rife-v4`; pads to a multiple of 64 and runs scales `[8, 4, 2, 1]`. `clipBackend(weightsURL:)` and
  its download peers (`+registerClip`, `rife-v4-clip`) double a clip's frame rate through
  `NFKMLXVideoBackend`, as HDv3's `rife-clip` does: each adjacent pair gains its frame at timestep 0.5, so
  `n` frames become `2n - 1`, written at twice the source rate. Oracle: the architecture
  vendored by ComfyUI-Frame-Interpolation (`rife_arch.py`, `arch_ver="4.17"`), whose own `IFNet.py`
  ships inside the model zip rather than in the repository; only one ComfyUI device helper needs
  stubbing.
  **Customization ships** at `full` (`NFKMLXRIFEv4Training.swift`), measured against the v4.15 training code
  hzwer/Practical-RIFE links from its README as Google Drive archives (kept under `<validation
  root>/reference-sources/practical-rife-train`). `run_reference.py rife_v4_training` runs that code's own
  `Model.update` on the CPU: `.cuda()` is an identity while it builds, `torchstat` is stubbed,
  `torchvision.models.vgg19` loads the local ImageNet weights, and `FlownetCas.module` returns the network
  the `DistributedDataParallel` wrapper would hold.
  - `NFKMLXRIFEv4Net.trainingPass` is `FlownetCas.forward` with the teacher. It takes a timestep per example
    and a scale per block, neither clamps nor pads, and blends the teacher's flow and raw mask by each block's
    sigmoid confidence over their sum plus 1e-3. The blocks emit that confidence as their sixth channel, and
    the warp runs a batch.
  - `NFKMLXRIFEv4Objective` is `Model.update`'s `loss_G`:
    - the VGG-19 term over `relu1_1`…`relu5_1` at weights 1/32…1 (`NFKMLXVGG19Features`), less 0.1 × SSIM
      (window 3, σ 1.5, stride 3);
    - plus each block's `encode_loss`, decayed by 0.8 a block;
    - plus 0.1 × the teacher term, the consistency term, and 0.05 × the decayed L1.
  - `encode_loss` compares the four features of a moving-average copy of the frame encoder. The reference's
    leaky ReLU runs in place, so the first three features it compares are activated. The objective copies
    the network's encoder when built and moves it 1% toward the network's after every update, as the
    reference's `soft_update` does. The reference copies the encoder before a checkpoint loads, so a
    fine-tune that follows its order scores features with a random encoder; the objective copies the
    loaded one.
  - `referenceOptimizer()` is AdamW at 1e-4 with decay 0.01 on every parameter. `referenceSchedule(steps:
    warmupSteps:)` is `get_learning_rate`: 2,000 updates of linear warm-up, then a half cosine to zero, plus
    1e-7. `fineTune` clips at 1, doubles each batch with its mirror, and draws the block scales per update
    (`[4, 2, 1, 1]` below 0.3, `[2, 1, 1, 1]` below 0.6, `[8, 4, 2, 1]` otherwise) from `scaleSeed:`.
  - Measured on the 4.13.2 release, two 96-pixel triplets at timesteps 0.5 and 0.25, mirror-doubled, the
    blocks at `[4, 2, 1, 1]`:
    - the frame, the teacher, and every loss term within float32 rounding of float64;
    - every gradient at the reference's float32 floor (1.3e-4 to 1.5e-3 from float64);
    - our forward on float64's updated weights and target 4.6e-8 from float64's total.
  - Adam's first update moves each weight by about the rate in its gradient's direction. 1,456 of the
    weights have gradients within float32 rounding of zero and step the other way from float64's. The tensors
    that move most hold one each, biases first, since a bias's gradient sums over every position. Those flips
    alone put the total after one update 2.7e-4 from float64; with float64's signs pinned it lands 7.4e-5
    away.
- `NFKMLXRAFT` (`@objc`) — real optical flow: the RAFT pipeline in `MLXNN` (shared feature encoder,
  all-pairs correlation volume + pyramid + bilinear lookup via `take` gather, context encoder, an
  iterative ConvGRU update). Run through `NFKMLXTensorBackend` (two frames `frame0`/`frame1` → a packed
  flow map under `NFKOutputImage`; raw `[H,W,2]` flow via `NFKMLXRAFTNet.flow`, the eighth-resolution
  field via `flowLow`). `+register` under `raft`. Faithful to RAFT-large (feature 256, 4 levels, radius
  4), including the convex-mask upsampling: each output pixel is a combination of its coarse 3×3
  neighborhood weighted by the mask the last update predicts (scaled ×0.25 as the reference does), over
  a zero-padded unfold. The default iteration count is low (6). Normalization is per encoder, as the
  reference `norm_fn` is: `fnet` uses a parameter-free InstanceNorm (`affine: false`, so the checkpoint
  carries nothing for it) and `cnet` uses BatchNorm, with `makeNet` setting eval mode for the running
  statistics. `flow` takes images in `0...1` and rescales to the trained `-1...1`; the correlation
  neighborhood is emitted in the reference's plane order (outer index shifts x, inner shifts y), which
  the trained 1×1 `convc1` depends on. The correlation lookup samples like the reference's
  `grid_sample(padding_mode: "zeros")`: a corner outside the map contributes nothing, where an edge
  clamp costs real accuracy (the lookup radius is 4 and the coarsest pyramid level is a few cells wide,
  so most of that neighborhood is outside). Converter `Tools/raft-to-safetensors/convert.py` renames
  `update_block`/`downsample`/`flow_head`/`mask`. Reference parity against princeton-vl's own RAFT on
  raft-things (eighth-resolution flow cosine 0.9999999999989, full-resolution 0.9999999999998); both
  sides run the same iteration count. Flow + round-trip tested under xcodebuild.
  The packed map is red `0.5 + dx / 64`, green `0.5 + dy / 64`, blue 0, so it clips at ±32 pixels; the
  raw field has no such bound. RAFT, RIFE, and RIFE v4 run behind `NFKMLXFramePairBackend`, which refuses a
  request missing either frame or holding two sizes before the tensor backend reaches MLX (a mismatched
  pair trapped in the network's broadcast). RAFT also refuses a side under 57 pixels, whose padded
  eighth-resolution map is too small for the four pyramid levels. `estimate` pads both frames to a multiple of 8 with
  replicate padding at the bottom and right; the reference's demo `InputPadder` in its default `sintel`
  mode splits that padding between both sides, which a follow-up could align.
  `NFKRAFTCorrelation` carries the package's first custom Metal kernel, written as a source string
  through `MLXFast.metalKernel` (no `.metal` file, nothing for a consumer's build to link, compiled and
  cached by MLX on first use). The elementwise path walks 81 planes per level doing four gathers each,
  so one lookup was over thirteen hundred dispatches, and the update runs it once per GRU iteration; the
  kernel does the same arithmetic with one thread per (pixel, plane). Measured at RAFT's own
  eighth-resolution geometry, 2753 ms against 3.98 ms at 60×80, about 730×. `gatherLookup` stays as the
  CPU-stream path, since a Metal kernel cannot dispatch there and the package lets a caller select the
  CPU; the kernel is held to it bit for bit, including the zero-padding at the edges where most of the
  neighborhood lies. A silent fallback to the gathers would fail nothing and make the model unusable, so
  `testTheDispatchChoosesTheFusedPathOnTheGPU` compares the dispatched result to the fused one exactly
  rather than timing anything.
  `NFKMLXRAFTTraining.swift` ports the step of `train.py` at 2888e15 (`run_reference.py raft_loss`, `llm` env,
  `IK_RAFT_SRC`, `--checkpoint raft-things.pth`, `IK_PARITY_RAFT_LOSS`, the released weights in float64). The loss is the
  mean absolute difference of each of 12 updates' upsampled flow, weighted 0.8 or 0.85 per update back from the last. The mean
  is over every pixel, so an unknown one, or one that moves 400 pixels, dilutes it. The coordinates are detached before each
  update. `NFKMLXRAFTStage` holds `train_standard.sh`'s four stages: AdamW at a peak of 4e-4, 1.25e-4, 1.25e-4, and 1e-4,
  a one-cycle over the run plus 100 updates that rises for its first twentieth, and a gradient norm of 1. Every stage but the
  first holds the context encoder's running statistics while its weights and biases train (`freeze_bn`), which
  `NFKRAFTContextNorm` does. The fused kernel has no gradient, so a training pass reads the volume with one `takeAlong` for
  each level. A crop is at least 128 pixels a side: below that the fourth level is one pixel wide, and the reference's
  sampler divides by zero. `trainingExample` draws the reference's two augmentors at the Sintel stage's resizing: the dense
  one for a `.flo` field, and `SparseFlowAugmentor` for a field with its own validity, whose vectors
  `NFKMLXFlowField.moved` carries to the nearest pixel (`run_reference.py raft_sparse`, `IK_PARITY_RAFT_SPARSE`). The colors
  change under Pillow's 8-bit arithmetic (`NFKPillowPicture`, `run_reference.py pillow_changes`, `IK_PARITY_PILLOW_CHANGES`).
  Measured on the released weights: the Sintel stage's loss 4.9087625 vs 4.908762 over 12 updates, the last flow within 1.9e-5
  pixels, each gradient's norm within 0.016%, and the lowest cosine 0.9999997 among those of at most 100,000 values;
  the first stage's loss 2.5227137 vs 2.5227137 over 4 updates, each norm within 0.06%, its running statistics within 1e-4. 45 of the two stages'
  gradients are zero in float64 (a bias that a normalization takes away) and stay under 1e-5 of the largest. The release reads
  a synthetic motion to 0.094 pixels, and 12 steps on such motions leave it at 0.049. 36 steps on labels at twice the motion
  take the error against those labels from 7.30 pixels to 1.92.
- `NFKMLXVideoBackend` / `NFKMLXVideoFile` — the first backend that produces video, and the AVFoundation
  decode/encode layer under it (the video counterpart of `NFKMLXWaveFile`). `NFKModalityVideo` and the
  `NFKInputVideo` / `NFKOutputVideo` keys were in the core's vocabulary with nothing emitting a clip.
  The backend reads an `NFKVideoAsset`, hands every frame to a `([MLXArray]) -> [MLXArray]` transform
  as `[H, W, 3]` in `0...1`, encodes what comes back, and returns a new `NFKVideoAsset`. The transform
  takes the whole sequence, not one frame, because that is what the models need: frame interpolation
  reads pairs and returns more frames than it took, and BasicVSR propagates state backward and forward
  through time, so upscaling a clip is not upscaling its frames independently. A per-frame model simply
  maps. `frameRateMultiplier` / `outputFramesPerSecond` carry the rate change a frame count change
  implies — a doubled clip written at the source rate is slow motion, not smoother footage, so the
  duration is what stays fixed. `NFKMLXRIFE.clipBackend` (`n` → `2n - 1` frames at twice the rate) and
  `NFKMLXVideoSR.clipBackend` (×4, `upscaleSequence`) are the shipped users. AVFoundation's synchronous
  property accessors are deprecated, so the reads go through a semaphore-blocked `loadTracks` /
  `load(.nominalFrameRate)`; the contract is synchronous and the caller is already off the render
  thread. H.264 needs even dimensions and one frame size per clip, and both are rejected explicitly
  rather than cropped or scaled where the change would be invisible in the result.
  What `NFKMLXVideoFile.read` returns (2026-12-06):
  - Orientation. `AVAssetReaderTrackOutput` hands back frames as stored, and a portrait recording is
    stored sideways with a `preferredTransform`. The read draws each frame through the transform
    (`upright`), so frames arrive as a player shows them and a written clip needs no transform. An
    axis-aligned transform copies pixels without interpolation. `NFKMLXVideoFileTests` compares the result
    with `AVAssetImageGenerator` at `appliesPreferredTrackTransform` for both quarter turns, the half turn,
    and a mirror.
  - Length. A clip past `frameLimit` (900) throws. `truncating: true` returns the first `frameLimit`
    frames, for a caller that consumes a prefix; the V-JEPA 2 backend is the one caller that passes it.
    Frames are decoded eagerly, about 8 MB each at 1080p, so the limit stays for a whole read. A caller
    that needs part of a long source reads only that part (2026-12-08): `read(_:frames:frameLimit:)`
    decodes the named indices (Wan Fun's control video at the clip's rate, Wan Animate's driving video,
    Wan S2V's pose frames), `read(_:last:)` the tail (SkyReels V3's extension reads its last 34), and
    `timing(of:)` counts frames and reads the rate without holding a frame.
  - Rate. `framesPerSecond` is the track's nominal rate, and the mean rate over the decoded frames'
    presentation times where the track states none. `presentationTimes` and `duration` carry each frame's
    own time; `hasUnevenTiming` is true where a frame lies half a frame or more off the grid its rate draws.
    A per-frame transform (the shared clip backend, SAM 2 video, Cosmos video reconstruction) writes a
    variable-rate source back at its own times through `write(_:timedAs:to:)`; a transform that changes
    the frame count or a requested rate writes at a uniform rate.
  - Color. The writer tags the track with BT.709 primaries, transfer function, and YCbCr matrix. The
    H.264 encoder converts RGB with the BT.709 matrix at every size, and an untagged track below
    high-definition sizes decodes with BT.601. Measured on 2026-12-08 through `AVAssetReader` in BGRA: a
    64 × 64 untagged clip read pure red back as 233, 0, 2 and 30, 180, 159 as 43, 197, 161; tagged, every
    channel lands within 2 code values of the written one. At 1280 × 1280 both match, since the decoder
    picks BT.709 there by size. `NFKMLXVideoFileTests` holds the 64 × 64 read-back to 6 code values.
  - Sound. `Soundtrack` muxes AAC beside the frames, cut to the clip's duration, as Wan's
    `merge_video_audio` keeps the shorter of the two. Wan S2V, SkyReels V3 avatar, and Wan Dancer carry
    the speech or music that drove the clip.
  Trained models are carried through the whole path in tests, not only the shape: a clip is built
  by translating a real photograph (a synthetic gradient measures nothing — the models are trained on
  photographs), and the assertions are about the result. RIFE's synthesized frame must correlate
  better with the true midpoint than with either neighbour (0.9981 against 0.9145 / 0.9104), which is
  what separates interpolation from copying a frame; BasicVSR's output must still be the source frame
  enlarged (0.9891). Both comparisons resize to a common size first — correlating a ×4 output against
  its small source compares the output's first rows and measures nothing, which read as a model
  failure at 0.805 until the comparison was fixed.
- `NFKMLXVideoSR` (`@objc`) — real video super-resolution: the complete **BasicVSR** (mmediting
  `BasicVSRNet`, ×4). **SPyNet** estimates flow between neighbors (coarse-to-fine pyramid, six
  five-conv modules; its ImageNet normalization tensors load from the checkpoint), and two
  propagation branches — backward and forward through time — warp their hidden features along that
  flow (`flowWarp`, a bilinear `grid_sample(align_corners=True)`: `zeros` padding for propagation,
  `border` inside SPyNet; the flow upsampling between pyramid levels is `align_corners=True` bilinear
  ×2, a separate grid from `resizeBilinear`). Fusion + two `PixelShufflePack` stages + `conv_hr`/
  `conv_last` reconstruct over a bilinear ×4 base. Bidirectionality means a frame draws on frames
  after it, so a clip goes through `NFKMLXVideoSRNet.upscaleSequence` whole; the backend upscales a
  single frame. `+register` under `video-super-resolution`. `remapReferenceKey` strips the
  checkpoint's `generator.` wrapper and maps the branches' positional `main.0`/`main.2` Sequential.
  Reference parity against mmediting's own BasicVSRNet on the released REDS4 checkpoint, over a
  three-frame translated clip (clip cosine 0.9999999999997946, mean |difference| 1.1e-7).
  Forward, bidirectional propagation, flow-warp identity/shift/padding-mode, remap, sequence, and
  round-trip tested.
  Default request (2026-12-05): each output frame's fusion and ×4 reconstruction runs over row strips with
  the tail's halo, one frame after another. The flows evaluate one pair at a time: a 16-frame 1280 × 720
  clip's 30 flows in one lazy graph end in Metal's "Invalid Resource" under the standing 256 MiB cache cap
  (`mlx-runtime-gotchas.md`). A 1024² frame peaks 6.43 GB and the 16-frame 720p clip 9.22 GB above the
  weights.
  Training: `NFKMLXVideoSRTraining.swift` follows open-mmlab/mmagic at 0a560bb (`configs/basicvsr/basicvsr_2xb4_reds4.py`).
  The loss is `CharbonnierLoss` (epsilon 1e-12) over every frame. Adam runs at 2e-4 with betas 0.9/0.99, the flow network at an
  eighth of it, and a cosine falls to 1e-7. One multiplier scales both groups here, so the flow network ends at an eighth of
  mmengine's floor. The reference freezes the flow network for its first 5,000 of 300,000 updates because the propagation
  branches start untrained; `NFKMLXVideoSRTrainable.propagation` is that stage, and the release starts at `everything`. The
  flow network's `mean` and `std` are buffers in the reference and stay frozen. The backward pass recomputes each flow, each
  propagation step, and each frame's reconstruction. `NFKVSRTail` holds the reconstruction's modules so its recompute
  carries only their gradients. The crop and the bicubic reduction are the image upscalers'
  (`NFKMLXSuperResolutionData`); one seed cuts every frame of a clip at one place.
  Measured on the released weights against the reference's own step (`basicvsr_loss`), two clips of four 48-pixel frames:
  in float64 the loss is 0.21249245 on both sides, and the 164 recorded gradients (those of at most 5,000 values) are equal
  at float32's resolution; the norm of every other parameter's gradient is within 1e-4. In float32 the enlarged clips'
  cosine is 0.999999999999, the gradient cosine floor 0.999989, and the farthest gradient 4.72e-3 from the reference's float64
  one, where the reference's own float32 lies up to 8.59e-3 from it. The float64 step is the proof here, because the
  reference is not steady in float32: about 150 of a step's 126 million activations fall on the other side of zero, and on
  another clip, with white noise as the target, holding them in place drops its farthest gradient from 7.71e-3 to
  4.73e-5. Of the 24 clip and target pairs compared, the
  steadiest moves by 9.07e-3 in the worst of seven float32 steps. A sample that crosses a pixel or the border moves a gradient
  by up to 0.1, so the record's clip keeps every sample 1.4e-5 pixels or more from one.
  A run on the release teaches it a degradation of its own, a copy at half the brightness: 60 steps over three-frame
  examples with 32-pixel patches at 5e-4 bring the loss below half of its first value, and the saved network restores the
  brightness of a clip.
- `NFKMLXWanAnimate` — the Wan 2.2 Animate 2 denoising transformer
  (`Wan-AI/Wan2.2-Animate-2-14B`, Apache-2.0), which drives a reference character image with the
  motion of a driving video. The block is the Wan adaLN block this package already ports — a
  `[1, 6, dim]` modulation added to the timestep projection and chunked six ways, a non-affine
  LayerNorm scaled and shifted before self-attention with a gated residual, an affine cross-attention
  norm, and a gated feed-forward — plus an image cross-attention branch in every block
  (`add_k_proj` / `add_v_proj` / `norm_added_k`) fed by the `img_emb` projector over CLIP embeddings.
  Its naming inverts the text-to-video port's: `norm3` is the affine cross-attention norm and `norm2`
  the non-affine pre-feed-forward one.
  The port is the reference mechanism, not the block. Generation runs two passes over one
  `NFKMLXWanAnimateKVCache`. `extractReference` runs the reference latents and stores every block's
  PRE-rotary keys and values, modulated at a fixed timestep of 1 and rotated on a grid the
  `referOffset*` values place away from the generation grid (`t` 1, `h` 0, `w` the reference grid's
  own width, which is what the released `refer_offset_w = -1` resolves to). `generate` runs a chunk of
  the video, rotates the cached keys onto that offset grid, and attends per frame over the whole
  video's generation buffer plus the reference tokens at that frame's index: generation frame `f`
  reads reference frame `f - 1`, and frame 0 reads none.
  The buffer is the full video's, so a chunk shorter than the video leaves zero-filled key positions
  inside it, and the reference's own buffer leaves zero-filled frames past what the cache holds.
  Those positions are NOT masked out. A zero key scores zero against every query, so each one adds
  `exp(0)` to the softmax denominator while contributing nothing to the numerator, and a port that
  drops them is right only at full length. `maskedAttention` reproduces the dilution by counting the
  zero positions instead of materializing them, which is also what keeps the memory to the real keys;
  the reference expresses the same pattern as a flex `BlockMask` over a 128-aligned buffer and needs
  `torch.compile` for it.
  The released 14B model is 32.8 GB in bf16 and its pipeline about 50 GB (DiT 32.8, umT5-XXL 11.4,
  CLIP 4.8, VAE 0.8), so it does not run on a 32 GiB machine and the path is DeepSeek V4's: numeric
  parity at a tiny random configuration, plus the released file held to the module by shape. Reference
  parity against diffusers' `WanAnimate2Transformer3DModel` across both passes — cached reference keys
  0.9999999999999837, reference pass 0.9999999999999781, generation pass 0.99999999999998, chunked
  generation pass 0.9999999999999801 — and the released `wan_animate_2_bf16.safetensors` header holds
  exactly: 1303 tensors consumed, none missing, none mismatched, none unaccounted.
  `moduleKey(forRelease:)` and `releaseKey(forModule:)` convert the original Wan naming the release
  ships (every block under an extra `block.` level, single-letter attention projections, `k_img` /
  `v_img` / `norm_k_img` for the image branch) to and from the module's. Two of the four pipeline
  stages are already at parity here: `videomodel/Wan-AI/vae.pth` is the Wan VAE and
  `models_t5_umt5-xxl-enc-bf16.pth` the umT5-XXL encoder; the remaining stage is an
  `open-clip-xlm-roberta-large-vit-huge-14` image encoder (4.8 GB). There is no `registerAll` entry
  and no backend, because neither can run what the machine cannot hold.
  **Customization is ruled out here, not skipped.** A training path needs an optimizer step over the
  weights, and the smallest released form is 32.8 GB against 32 GiB of unified memory; the tiny
  configuration a test can train is not the released model. The oracle is `wananimatevenv` (Homebrew
  3.12, diffusers 0.40.0, torch 2.14.0), which is the only environment here carrying
  `WanAnimate2Transformer3DModel` — the 3.9 environments top out at diffusers 0.36.
- `NFKMLXWanAnimateGenerator` (`@objc`) — Wan 2.2 Animate 2 end to end from its diffusers release
  (`Wan-AI/Wan2.2-Animate-2-14B-Diffusers` as `wan2.2-animate-14b`, and the distilled
  `…-Distilled-Diffusers` as `wan2.2-animate-14b-distilled`; Apache-2.0), measured against diffusers'
  modular `WanAnimate2Blocks` / `WanAnimate2DistilledBlocks`. The original-layout repository
  (`Wan-AI/Wan2.2-Animate-2-14B`: `.pth` encoders, no configuration files) is not read; its transformer
  header is the one `testWanAnimateMatchesTheReleasedShapes` holds. The stages:
  - umT5-XXL (`NFKMLXT5Encoder`) for the prompt, the negative prompt, and the fixed reference prompt
    `人物动作的参考视频`. The modular pipeline tokenizes the prompt as written, with no whitespace cleanup.
  - The image encoder, `NFKMLXWanAnimateImageEncoderNet`: transformers' `CLIPVisionModel` (open-clip's
    XLM-RoBERTa ViT-H/14 visual tower, exact gelu) read at `hidden_states[-2]`, so the last block and
    the post-norm never run. Its input is the −1…1 frame resized to 224 by torch's non-antialiased
    bicubic (a = −0.75), mapped to 0…1 and normalized by CLIP's mean and std. It encodes the reference
    image (every denoising pass) and the driving video's first padded frame (the extract pass).
    transformers 5 saves the class without its `vision_model.` level; the release, saved by 4.57,
    has it, and the loader reads the release's names.
  - The Wan 2.1 autoencoder (`NFKMLXWanVideoVAENet`), the encode its deterministic mean, standardized
    by multiplying by the reciprocal standard deviation and undone by dividing by it, as the reference
    writes it.
  - The schedule the release's `scheduler_config.json` names (`NFKMLXWanAnimateSchedule`):
    `DPMSolverMultistepScheduler` (dpmsolver++, flow, midpoint, shift 5) for the standard release and
    `FlowMatchEulerDiscreteScheduler` (static shift 5) for the distilled one. The standard config writes
    `lambda_min_clipped: -Infinity`, which only a JSON5 read accepts. The variant is read from the
    scheduler class.
  The segment loop (`NFKMLXWanAnimatePipeline`), per the reference's blocks:
  - Frame size: the reference image's size rounded to multiples of 16 sets the aspect ratio (Python's
    `round`, ties to even), the target area sets the size, both sides truncated to multiples of 16. The
    crop box uses the ROUNDED image size while the letterbox paste uses the TRUE one, so the two can
    differ by a row (1920 × 1080 into 640 × 800 gives a 528 × 944 frame and a 527-row crop).
  - Letterbox: PIL's 8-bit resample (`NFKMLXPILResample`), bicubic for the image and bilinear for the
    video, pasted on black at `((W − w) / 2, (H − h) / 2)`.
  - Frame rate: the nearest source frame to each target time, ties to even; the backend resamples from
    the movie's own rate.
  - Zigzag padding: the last `padding` real frames appended reversed, so every segment is
    `segmentLength` frames. A clip shorter than its own padding is refused: the reference's slice wraps
    below zero there and its segment shapes no longer agree.
  - Per segment: the driving slice encoded on its own (the causal autoencoder makes slicing one
    whole-video encode a different computation) under an all-ones mask; the previous segment's last
    `carriedFrames` decoded frames, zeros after, encoded under a mask of those frames (the bicubic
    resize the reference applies is to the same size, an identity); fresh noise, schedule, and cache;
    the extract pass; the guided loop; the decode of the latent frames after the reference frame, the
    first `carriedFrames` dropped after the first segment.
  - Guidance: the unconditional pass skips block 9 by index (`unconditionalSkippedBlock`), a constant
    in the reference's forward; a stack of fewer blocks skips none. Both passes of a step run block by
    block (`generate(…passes:…)`), so a streamed block is read once per step.
  Runtime: staged residency (encoders, then transformer + autoencoder); `.streamed` holds the first
  transformer blocks that fit and reads the rest from the release on every pass (bit-exact against held
  blocks); `quantizationBits` 2 to 8 packs every linear layer inside the blocks as each block loads, so
  the bfloat16 form is never held whole (the released transformer at 8 / 6 / 4 / 3 / 2 bits: 17.65 /
  13.61 / 9.58 / 7.56 / 5.54 GB, against 32.79 GB). A packed transformer does not stream. Precision
  `.checkpoint` keeps every stage's stored type (bfloat16, the autoencoder float32); `.float32` widens all
  of them. The model has no key-value cache across requests, no draft, and no streamed partial output:
  each segment's frames exist only once its loop ends, and the backend reports progress per step.
  **Measured on a test-dev release.** `Tools/wan-animate-testdev/make_testdev.py` builds every component
  through its own reference class from the release's own `config.json`, with only the size keys reduced
  (transformer 64 wide, 2 heads, 10 blocks; umT5 32 wide over the full 256,384-token vocabulary;
  CLIP 1,280 wide, which the transformer's projector reads, 3 layers; autoencoder base width 8), seeds the
  weights, and saves them in the release's stored types, so the directory carries the release's layout,
  file names, and keys. The release's tokenizer, scheduler, image processor, and index files are copied.
  `run_reference.py wan_animate_pipeline` runs the modular blocks over it at float32: a 70 × 50 reference
  image and a 17-frame 30 × 40 driving clip at 30 fps, resampled to 13 frames, letterboxed to 64 × 48,
  padded to 17, two 9-frame segments carrying one frame, three steps. Standard release (DPM-Solver++, guidance 3, the unconditional pass skipping block 9): prompt features 0.9999999999998531, reference prompt 0.9999999999999162, reference image CLIP 0.9999999999994768, driving frame CLIP 0.9999999999994958, reference latents 0.9999999999999623, clip 0.9999999999992298 (max |difference| 4.5e-6).
  Distilled release (Euler, no guidance): the same encoder figures and clip 0.9999999999992134 (max |difference| 4.9e-6). The token ids of all three prompts are exact, and the letterboxed image and video agree with PIL's to 1e-6. An 8-bit packed transformer holds the clip at 0.999999113826966 against float32. The released stages are held to their loaders by shape
  (`testTheReleaseMatchesItsLoaders`: transformer 1303, umT5 242, image encoder 519, autoencoder 194
  tensors, none missing, mismatched, or unconsumed). Customization is ruled out as for the transformer.
- Wan 2.2 Animate 2 LoRA fine-tuning (`NFKMLXWanAnimate.fineTune`, `NFKMLXWanAnimateTraining.swift`) — as
  DiffSynth-Studio trains it (1e8ae1d, `lora/Wan2.2-Animate-2-14B.sh`; Wan-Video publishes no training
  code). The trainer runs both passes in one forward (`forward_origin`): the reference pass over the
  driving video's latents at timestep 1, then the generation pass over the noised stack of the reference
  image's latent and the clip's latents, the whole stack in the loss. The port's training forward
  (`NFKMLXWanAnimateNet.trainingPrediction`) runs `forward_origin` as DiffSynth does, block by block: each
  block's reference pass, then its generation pass over the keys and values that pass just formed, so no
  block's keys and values outlive it. Its prediction equals `extractReference` into a cache followed by
  `generate` over it, exactly. LoRA on the blocks' `self_attn.q/k/v`
  (rank 32, alpha 32), DiffSynth's Wan sampler and Gaussian weight (`NFKMLXWanTrainingPreset.diffSynth`'s
  objective), AdamW 1e-4, weight decay 0.01, warm-up 5. The adapters save under the release's original
  names with PEFT's `.default` level and the scaling folded into the up weight, as DiffSynth's loader fuses
  at 1; `NFKMLXWanLoRA` reads them back. `NFKMLXWanAnimateGenerator.trainingExample` builds an example with
  the generator's own encoders, following `WanVideoUnit_Animate2VAEEmbedder`: the condition is the
  reference image's all-ones mask and latent, then a zero-mask slot over the latents of a zero clip; the
  driving latents carry an all-ones mask; the image features are the reference image's and the driving
  video's first frame's. The reference prompt defaults to the one generation reads; DiffSynth's dataset
  supplies its own (`animate2_prompt_ref`).
  DiffSynth's attention is `torch.compile`d flex attention, which runs on no CPU here and has no CPU
  backward, so the oracle evaluates it densely from DiffSynth's own mask and score functions
  (`_diffsynth_dense_flex_attention`: `softmax(score_mod(q·kᵀ·scale))` over the admitted keys, zeros where
  none is admitted). Measured (`run_reference.py wan_animate_lora_diffsynth`, wantrain-diffsynth env,
  DiffSynth's own tiny `WanAnimate2Transformer` under its LoRA, `FlowMatchSFTLoss` over
  `model_fn_wananimate`): prediction 1.0000000; loss 1.9610462 against 1.9610443; lowest of 12 adapter
  gradients 0.99999994. A QLoRA run over the Animate test-dev release at 8 bits trains from examples the
  generator builds.
  The recipe passes `--use_gradient_checkpointing`, under which DiffSynth checkpoints each block's
  `forward_origin`. `NFKMLXWanAnimateNet.recomputesBlocksInBackward`, on by default in `fineTune`, does the
  same: each block's pair of passes runs through `NFKMLXCustomFunction.recomputed` over the block's trainable
  arrays and both passes' hidden states, with the cotangent wait and the parameter-gradient ordering
  (`mlx-runtime-gotchas.md`, "A recomputed block's backward needs two orderings"). The loss and every
  adapter gradient are bit-identical to the plain backward's, the plain backward held equal to itself first
  (`testRecomputingBlocksInTheBackwardKeepsTheLossAndGradients`). One LoRA step at the release's geometry in
  its stored bfloat16 (`testALoRAStepAtTheReleasedGeometryHoldsOneBlockAtATime`, rank 32, a 13-frame
  640 × 352 clip: 4,400 generation tokens, 3,520 reference tokens, 512 text and 257 image tokens a pass), MLX
  peak, 2026-11-22:

  | Blocks | Plain | Recomputed |
  |---|---|---|
  | 1 | 15.501 GB | 15.905 GB |
  | 2 | 31.326 GB | 17.163 GB |

  A plain block adds 15.825 GB to the step and a recomputed one 1.258 GB, its bfloat16 weights included. The
  test runs the plain arm at 1 block only, since its 2-block arm reaches the standing resident limit; its bars
  are 18 GiB for 2 recomputed blocks and 2 GiB a block. The 40-block release's step at this clip is
  unmeasured.
- `NFKMLXWanFunGenerator` (`@objc`) — the six Wan 2.2 Fun releases (alibaba-pai, Apache-2.0), end to end from
  their original-layout directories, at reference parity against VideoX-Fun's own `Wan2_2FunControlPipeline` and
  `Wan2_2FunInpaintPipeline` (aigc-apps/VideoX-Fun at 98fffa9). `NFKMLXWanFunVariant` names them:
  - 5B (`Wan2.2-Fun-5B-Control` @b8bc1a65, `-InP` @d3e911d5, `-Control-Camera` @4dde4056): Wan 2.2 TI2V-5B's
    geometry (3072 wide, 30 blocks) and the Wan 2.2 autoencoder (48 latent channels, 16× spatially);
  - A14B (`Wan2.2-Fun-A14B-Control` @297be6d5, `-InP` @2d27b954, `-Control-Camera` @da1f119d): two 14B experts
    (`high_noise_model/`, `low_noise_model/`) over the Wan 2.1 autoencoder; the high-noise expert runs every step at
    or above timestep 900, the `boundary` of VideoX-Fun's `config/wan2.2/wan_civitai_i2v.yaml`.
  The release defaults are VideoX-Fun's examples' (`examples/wan2.2_fun/predict_*.py`), since the repositories
  state none: Euler at a flow shift of 5 (`NFKMLXFlowMatchConfiguration.wan`), 50 steps, guidance 6, and 121
  frames of 704 × 1280 at 24 fps (5B) or 81 of 480 × 832 at 16 fps (A14B). A start or end image and an inpainting
  video with its mask fill the same condition, so a backend request gives one or the other, a mask with its video
  and an end image with a start image; any other combination is refused before a video decodes.
  - **The original layout** (`NFKMLXWanOriginalRelease`). The transformer's `config.json` and safetensors carry
    the original Wan names, the autoencoder is `Wan2.2_VAE.pth` or `Wan2.1_VAE.pth`, and umT5 is
    `models_t5_umt5-xxl-enc-bf16.pth` with its tokenizer under `google/umt5-xxl/`. The family shares these three
    files byte for byte (LFS sha256, 2026-11-26): every Fun release, S2V, VACE-Fun, Wan-Dancer, and SkyReels V3. The
    transformer names map as diffusers' `convert_wan_transformer_to_diffusers` maps them (`norm3` is the affine
    cross-attention norm, `modulation` the scale-shift table); the autoencoder's as `convert_vae` (Wan 2.1, whose
    decoder groups the flat list `numResBlocks + 1` residual blocks then an upsampler) and `convert_vae_22`; umT5's
    original `T5Encoder` names as transformers' `UMT5EncoderModel` (`gate` is `wi_0`, `fc1` is `wi_1`). Neither
    `.pth` carries a configuration, so the autoencoder's widths and umT5's geometry are read from the tensors.
  - **The tokenizer** is `google/umt5-xxl/tokenizer.json`'s fast tokenizer: the SentencePiece model's Unigram
    pieces behind a normalizer that replaces every run of two or more spaces with one and applies no character
    map. The bare `spiece.model` keeps a double space as an extra `▁` piece. VideoX-Fun passes the prompt as
    written, with no other cleanup.
  - **The transformer** is `NFKMLXWanTransformerNet` with three Fun inputs and the original arithmetic
    (`formsSinusoidsInFloat64`: the timestep sinusoid and the rotary angles in float64, as `sinusoidal_embedding_1d`
    and `rope_params` form them). `ref_conv` patchifies a reference image's latent into a frame of tokens ahead of
    the clip: rotary frame 0, the clip's frames shifted by one, the timestep of the last clip token, dropped before
    the unpatchify. The camera adapter (`control_adapter`, VideoX-Fun's `SimpleAdapter`) pixel-unshuffles a
    Plücker embedding by 8 (A14B) or 16 (5B), patchifies it, runs one residual block, and adds it to the patch
    embedding. A 5B release reads a timestep per token (`NFKWanConditioning.tokenTimesteps`, held as distinct
    values and an index so a clip never holds a modulation per token).
  - **The conditions** (`NFKMLXWanFunConditions`, `NFKMLXWanFunPipeline.prepare`) follow the pipelines' code. The
    input channels are the noise, the control latents (a Control release; zeros without a control video), the
    mask latents, and the masked video's latents: 148 for 5B Control, 100 for 5B InP and Camera, 52 and 36 for
    A14B. The mask repeats pixel frame 0 four times and folds every four frames into a latent frame's channels,
    then resizes trilinearly with `align_corners=False`, the first latent frame apart (`resize_mask`). A 16×
    autoencoder's release also forms the latent mask (trilinear, `align_corners=True`): each token's timestep is
    the step's times the mask, subsampled by the patch, and where the first frame is wholly kept every step blends
    the masked latents back. VideoX-Fun's Inpaint pipeline takes that path where `transformer.config.dim == 3072`,
    and its Control pipeline where the autoencoder compresses 16×; the two agree on every release. A start and an
    end image are the inpainting video and mask `get_image_to_video_latent` builds. `NFKMLXWanCameraTrajectory`
    reads a CameraCtrl pose file and builds the Plücker embedding as `process_pose_file` and `ray_condition` do
    (poses relative to the first in float64, intrinsics rescaled from 1280 × 720, normalized rays, `o × d` then
    `d`).
  - **Measured on test-dev releases** (`Tools/wan-fun-testdev/make_testdev.py`: each release's own `config.json`
    with 48 wide, 2 heads, 2 blocks, ffn 96, text 32; umT5 at 32 wide over the released vocabulary; the Wan 2.2
    encoder at 16 wide and its released 256-wide decoder, the Wan 2.1 autoencoder at its released width; the 5B InP
    transformer keeps 3072 wide and 24 heads, the value VideoX-Fun's Inpaint pipeline reads). `run_reference.py
    wan_fun_pipeline` (videoxfun env) runs 9 frames, three steps, guidance 4, three runs per release: every frame
    generated (with a control video or a camera trajectory, and a reference image where the release reads one), a
    kept start and end image, and a kept rectangle on frames 2 onward (fractional token timesteps, no blend).
    Token ids are exact and the prompt features 0.9999999999999197. Final latents and clip, first run:

    | Release | Final latents | Clip |
    |---|---|---|
    | 5B Control | 0.9999999999998469 | 0.9999999999799478 |
    | 5B InP | 0.9999999999794134 | 0.9999999999484279 |
    | 5B Control-Camera | 0.9999999999999299 | 0.9999999999801937 |
    | A14B Control | 0.9999999999998088 | 0.9999999999964444 |
    | A14B InP | 0.9999999999998035 | 0.9999999999962969 |
    | A14B Control-Camera | 0.9999999999999574 | 0.9999999999967171 |

    The start-image and masked runs sit at 0.99999999997 or closer on every release; the 5B InP rows are the
    3072-wide transformer's. The condition channels read 0.9999999999972 or closer, the reference latent
    0.9999999999988, the camera embedding from VideoX-Fun's own `asset/Zoom_In.txt` 0.9999999999999966 (largest
    difference under 1e-5), and the A14B expert of every step matches. The generator through each residency gives
    the pipeline's figures; a staged load and a streamed block compute exactly as held ones; an 8-bit pack holds the
    latents above 0.999.
  - **Released transformers held by shape** (`testEveryFunReleaseMatchesItsLoader`, `IK_SHAPES_ROOT`
    `wan22-fun-*`): 5B Control 827, InP 825, Control-Camera 831 tensors; each A14B expert 1097, 1095, and 1101; none
    missing, unconsumed, or mismatched. No released-weight run: a 5B release is 24 GB and an A14B release about 70 GB.
  - Runtime: staged residency (umT5, then the autoencoder with the 5B transformer, or each A14B expert as a stage
    of its own, held only for its own steps); a streamed transformer reads the blocks the plan cannot hold from
    the release on every pass; `quantizationBits` 2 to 8 packs the blocks' linear layers as each block loads
    (`NFKMLXWanBlockedLoad` with the original names); precision `.checkpoint` (bfloat16 as stored) or `.float32`.
    umT5 widens to float32 where the plan affords it. The model has no key-value cache across requests, no draft,
    and no streamed partial output; the backend reports progress per step. Not built: VideoX-Fun's TeaCache,
    CFG-skip, and RIFLEx options, which change the sampling rather than reproduce it.
- Wan 2.2 Fun LoRA fine-tuning (`NFKMLXWanFunGenerator.fineTune`, `NFKMLXWanFunTraining.swift`) — the A14B
  releases as DiffSynth-Studio trains them (1e8ae1d, `lora/Wan2.2-Fun-A14B-Control.sh`, `-InP.sh`,
  `-Control-Camera.sh`), the 5B releases as VideoX-Fun does (`scripts/wan2.2_fun/train_control_lora.sh`), which
  DiffSynth-Studio does not train. `trainingExample(video:prompt:conditions:)` builds an example with the
  generator's own encoders and the sampler's own condition preparation; DiffSynth's Fun units
  (`WanVideoUnit_FunControl`, `_FunReference`, `_FunCameraControl`, `_ImageEmbedderVAE`) build the same channels
  for a frame-wise mask. The objective runs the transformer's original forward over the example's conditions
  (`NFKMLXWanObjective.prediction`).
  - DiffSynth (`NFKMLXWanFunGenerator.diffSynthPreset(expert:)`): `NFKMLXWanTrainingPreset.diffSynth` on the
    expert's side of 0.358 (timestep 900), rank 32 on `q,k,v,o,ffn.0,ffn.2`. Measured (`run_reference.py
    wan_fun_lora_diffsynth`, wantrain-diffsynth env, DiffSynth's own `WanModel` with `has_ref_conv` or
    `add_control_adapter` under its LoRA, `FlowMatchSFTLoss` over `model_fn_wan_video` with `y`,
    `reference_latents`, and `control_camera_latents_input`): Control prediction 0.9999999999999518, loss
    1.9878968 against 1.9878968; Camera prediction 0.9999999999998113, loss 3.8798108 against 3.8798115; every
    adapter gradient at cosine 1.0000000000 to ten places.
  - VideoX-Fun (`NFKMLXWanTrainingPreset.videoXFun(expert:)`): an index uniform over the scheduler's construction
    table (`NFKMLXWanSigmaSampler.videoXFun`, diffusers' `FlowMatchEulerDiscreteScheduler` at shift 5), an A14B
    expert's side split at the entry nearest timestep 900, no loss weight, every element whose error exceeds 50
    dropped (`custom_mse_loss`), rank 64 at alpha 32 on `q,k,v,ffn.0,ffn.2` (`.queryKeyValueAndFeedForward`),
    AdamW at 1e-4 with weight decay 0.03 and epsilon 1e-10, a constant rate, the gradient norm clipped to 0.05, and
    the kohya layout VideoX-Fun saves beside its PEFT file. A 5B example carries its latent mask
    (`NFKMLXWanTrainingExample.latentMask`): the trainer sets every frame after the first to 1, and where the first
    is wholly kept it blends the masked latents into the noised latent and those tokens read timestep 0. The
    step is inline in the training loop, so `run_reference.py wan_fun_lora_videoxfun` transcribes its lines over
    VideoX-Fun's own transformer under PEFT: the 5B case (3072 wide, the first frame kept, a 12-token prompt the
    forward pads to 512) prediction 0.9999999999969619, loss 21.845076 against 21.845083, lowest gradient
    0.999999998378; the A14B low-noise case prediction 0.9999999999999551, loss 2.0726695 against 2.0726695,
    lowest gradient 0.999999999951. The A14B case carries a 512-token prompt: under 12 tokens and 500 padding
    rows its cross-attention query and key gradients fall near 1e-8, where float32 cancellation leaves them
    at cosine 0.9999982 and they discriminate nothing.
  - `testAFunExpertTrainsSavesAndReloadsThroughItsFactory` and `testA5BReleaseTrainsUnderVideoXFunsRecipeAndReloads`
    train on test-dev examples the generator builds, save in each trainer's layout, merge back into a fresh network
    from the factory (within 1e-4 at float32), and load through `addAdapter(at:scale:expert:)`. A 14B expert trains
    over a packed base (`network(directoryURL:expert:quantizationBits:precision:)`, QLoRA).
- Wan 2.2 VACE-Fun A14B (`NFKMLXWanFunGenerator`, `NFKMLXWanFunVariant.vaceA14B`, `wan2.2-vace-fun-a14b`;
  `alibaba-pai/Wan2.2-VACE-Fun-A14B` @4438caab, Apache-2.0, 81.2 GB) — the Fun A14B layout with VACE blocks in each
  expert. Measured at reference parity against VideoX-Fun's own `Wan2_2VaceFunPipeline` (aigc-apps/VideoX-Fun at
  98fffa9). The defaults are `examples/wan2.2_vace_fun/predict_*.py`'s with `config/wan2.2/wan_civitai_t2v.yaml`:
  Euler at a flow shift of 12 (`NFKMLXFlowMatchConfiguration.wanVACEFun`), 50 steps, guidance 5, the high-noise
  expert at and above timestep 875, and 81 frames of 480 × 832 at 16 fps.
  - **The VACE blocks** (`NFKMLXWanConfiguration.vaceLayers`, `vace_blocks`, `vace_patch_embedding`) are Wan blocks
    that run ahead of the main loop over a 96-channel context (`forward_vace`). The context is patchified. The
    first control block adds its projection (`before_proj`) to the clip's tokens, and each later one reads the
    previous one's output. All of them share the main blocks' modulation, text, and rotary tables. Each output's
    `after_proj` is a hint, which the block `vace_layers` names (0, 5, …, 35) adds after itself at
    `vace_context_scale`. The released names map as the main blocks' do, under `vace_blocks.N`.
  - **The context** (`NFKMLXWanVACEConditions`, `NFKMLXWanFunPipeline.prepareVACE`) follows `vace_encode_frames`,
    `vace_encode_masks`, and `vace_latent`:
    - the input is the control video, or the video where the mask (binarized at 0.5) keeps it, in `-1...1`;
    - its part outside the mask and its part inside it encode separately into 32 channels;
    - each subject image encodes alone, with zeros for its inside part, as a latent frame ahead of the clip;
    - the mask folds each 8 × 8 pixel block into 64 channels, resampled to the latent frames by nearest-exact
      interpolation, with zeros for the subject frames;
    - the noise covers the subject frames too, and they drop before the decode.

    A start and an end image are the video and mask `get_image_to_video_latent` builds.
  - **Measured on a test-dev release** (`Tools/wan-fun-testdev/make_testdev.py` on the release's small files, both
    reduced blocks VACE-fed). `run_reference.py wan_vace_fun_pipeline` (videoxfun env) runs 9 frames of 32 × 48,
    three steps, and guidance 5, twice: a control video with one subject image, then a video kept outside a
    rectangle on frames 2 onward. Token ids are exact and the prompt features 0.9999999999999197. The control run
    reads its VACE context at 0.9999999999997381, the final latents at 0.9999999999998047, and the clip at
    0.9999999999966065; the masked run reads 0.9999999999986078, 0.9999999999998026, and 0.9999999999965555. Each
    step's expert matches. The generator through each residency gives the pipeline's latents. A staged load and a
    streamed block compute exactly as held ones; an 8-bit pack holds the latents above 0.999.
  - **Released transformers held by shape** (`testEveryFunReleaseMatchesItsLoader`, `wan22-vace-fun-a14b-high` and
    `-low`): 1331 tensors each, 236 of them the VACE blocks', none missing, unconsumed, or mismatched.
  - Runtime: the Fun A14B staging, streaming, and packing. A packed load packs the VACE blocks' linear layers with
    the main blocks'. A streamed transformer streams its main blocks; the eight VACE blocks (5.6 GB of an expert's
    34.7 GB at bfloat16) stay held, because the layer stream walks one block list.
- Wan 2.2 VACE-Fun LoRA fine-tuning (`NFKMLXWanFunGenerator.vaceDiffSynthPreset(expert:)`) — DiffSynth-Studio's
  recipe (1e8ae1d, `lora/Wan2.2-VACE-Fun-A14B.sh`): the Fun A14B recipe on the expert's side of 0.358, on the VACE
  blocks alone (`--lora_base_model vace`, `NFKMLXWanLoRATargets.vaceAttentionAndFeedForward`).
  `trainingExample(video:prompt:vace:)` builds the clip's latents, led by each subject image's latent
  (`WanVideoUnit_InputVideoEmbedder`), and the context the sampler prepares (`WanVideoUnit_VACE`). The loss reads
  every frame. Measured (`run_reference.py wan_vace_fun_lora_diffsynth`, wantrain-diffsynth env: DiffSynth's own
  `WanModel` and `VaceWanModel`, split from the test-dev's low-noise expert, the LoRA on the VACE model):
  prediction 0.9999999999999534, loss 3.1937010 against 3.1937015, and the lowest of the 20 adapter gradient
  cosines 0.999999999907. `testAVACEFunExpertTrainsSavesAndReloadsThroughItsFactory` saves in DiffSynth's layout, merges
  into a fresh expert from the factory (20 layers), and loads through `addAdapter(at:scale:expert:)`.
- `NFKMLXWanS2VGenerator` (`@objc`) — Wan 2.2 S2V-14B (`Wan-AI/Wan2.2-S2V-14B` @dab4e9c5, Apache-2.0), speech-to-video:
  a reference image of a person speaking or singing a speech track, optionally driven by a pose video. Measured at
  reference parity against Wan-Video/Wan2.2's own `WanS2V.generate` (1ea34ff). The release is the original layout
  (`NFKMLXWanOriginalRelease`): umT5, `Wan2.1_VAE.pth`, the transformer's `config.json` and four bfloat16 shards
  (32.6 GB), and `wav2vec2-large-xlsr-53-english/` (1.3 GB at float32). The defaults are the release
  configuration's and `generate.py`'s: segments of 80 frames at 16 fps, as many as the speech covers, each over
  the official flow UniPC at a shift of 3 for 40 steps, guidance 4.5, the S2V negative prompt, and a clip within
  1280 × 720 pixels whose shape follows the reference image (`get_size_less_than_area`, sides multiples of 64).
  - **The transformer** (`NFKMLXWanS2VNet`, `WanModel_S2V`) runs the Wan block over three token kinds, marked by
    a learned embedding (`trainable_cond_mask`). The clip's tokens carry the pose latents' patches added
    (`cond_encoder`). The reference image's tokens sit at rotary frame 30. The previous segment's last 19 latent
    frames are frame-packed (`FramePackMotioner`, buckets 1, 2, and 16 patchified at 1×, 2×, and 4×), and their
    rotary frames run negative through `np.linspace(...).astype(int)` spreads with the conjugate rotation. The clip
    modulates at the step's timestep and every other token at timestep 0 (`zero_timestep`, two modulation rows).
    After each of the 12 `audio_inject_layers`, each latent frame's clip tokens pass an AdaIN on that frame's global
    audio token (diffusers' `AdaLayerNorm` with `chunk_dim=1`: shift first, then scale, eps 1e-5) and attend over its
    five audio tokens. The audio encoder (`CausalAudioEncoder`) weighs wav2vec2's 25 hidden states by a SiLU of
    learned weights and runs causal replicate-padded convolutions (`MotionEncoder_tc`) over the 73 motion frames'
    copies of the first bucket ahead of the segment's.
  - **The audio front end** (`NFKMLXWanS2VPipeline.audio`) follows `AudioEncoder`: the waveform normalized per
    utterance, wav2vec2's hidden states as transformers 4.51 lists them for a stable-layer-norm encoder (the
    encoder's input, each layer's output but the last, and the final layer norm's output), linear interpolation
    from 50 to 30 fps (`align_corners=True`, the positions in float32 as torch's CPU kernel forms them), and
    `get_audio_embed_bucket_fps`, which reads the feature frame nearest each video frame (NumPy's round half to
    even) and zeros past the speech. The official `requirements.txt` pins transformers 4.49 to 4.51.3.
    transformers 5 lists the last layer's raw output as the last hidden state, so a 5.x oracle's audio features
    read 0.987 against the release's arithmetic.
  - **The prompt** passes the official tokenizer's cleanup (`NFKMLXWanPromptCleaning`, `whitespace_clean(basic_clean(text))`):
    the character-level fixes of ftfy 6.3's `fix_text`, HTML unescaped twice, and whitespace collapsed. ftfy's
    fullwidth-to-halfwidth fix turns the S2V negative prompt's `，` into `,`. Mojibake repair and all named HTML
    references but six are not applied.
  - **The sampler** (`NFKMLXWanS2VPipeline.generate`) follows `generate()`. The first segment's motion frames are
    blank and dropped: it decodes from the reference latent and drops its first three frames. Each later segment
    reads the latents of the last 73 decoded frames. `startsFromReference` (`--start_from_ref`) puts the reference
    in the last six motion frames and keeps the first segment's. A pose video's frames are padded with −1 to the
    segments' length, and each segment encodes with its first frame ahead (`load_pose_cond`); without one the pose
    latents are zeros. The unconditional pass reads the negative prompt and silent audio. The schedule is
    `FlowUniPCMultistepScheduler`'s (`NFKMLXUniPCScheduler.setOriginalTimesteps`): `linspace(float32(0.999), 0)`
    shifted, each timestep truncated, under the same predictor-corrector diffusers' solver runs.
  - **Measured on a test-dev release** (`Tools/wan-s2v-testdev/make_testdev.py`). It uses the release's own
    `config.json` at 48 wide, 2 heads, and 2 blocks, both injecting audio, ffn 96, text 32. Alongside: umT5 at 32
    wide over the released vocabulary, the Wan 2.1 autoencoder at its released width, and wav2vec2 at 32 wide over
    the released 24 layers with the release's `weight_g`/`weight_v` names. `run_reference.py wan_s2v_pipeline` (the
    `wans2v` env) runs the official `generate()` unchanged. Its setup is a 64 × 128 reference, 0.8 s of 16 kHz
    speech (two 8-frame segments), three steps, guidance 4.5, and shift 3. On the CPU at float32,
    `flash_attention` becomes a float substitute (`Tools/wan-s2v-testdev/wan_shims.py`). The run is plain, then
    repeated with a pose video three frames short and `init_first_frame`. Results:
    - token ids exact, including the cleaned negative prompt;
    - prompt features 0.9999999999999358 and negative features 0.9999999999999095;
    - audio input values 0.9999999999999958, audio features 0.9999999999997524, audio buckets 0.9999999999997777;
    - audio local tokens 0.9999999999998374 and global tokens 0.9999999999999027;
    - reference latent 0.9999999999983651, and pose latents 0.9999999999966728 or closer;
    - every transformer call 0.9999999999992459 or closer;
    - clip 0.9999999999707869, and the pose run's clip 0.9999999999442221.

    The released transformer is held by shape (`testTheReleasedTransformerMatchesItsLoader`, `IK_SHAPES_ROOT`
    `wan22-s2v-14b`): 1260 tensors, none missing, unconsumed, or mismatched. The generator gives the pipeline's clip
    through every residency. A staged load and a streamed block compute
    exactly as held ones, and an 8-bit pack holds the clip above 0.999. No released-weight run: the release is
    49 GB.
  - Runtime: staged residency (umT5, then wav2vec2, then the transformer with the autoencoder, which every segment
    reads in turn). A streamed transformer reads the blocks the plan cannot hold from the release on every pass,
    and `quantizationBits` 2 to 8 packs the blocks' linear layers as each loads. Precision is `.checkpoint`
    (bfloat16 as stored) or `.float32`, and umT5 widens to float32 where the plan affords it. The model has no
    key-value cache across requests, no draft, and no streamed partial output; the backend reports progress per
    step. Not built: the CosyVoice text-to-speech front end (`--enable_tts`), a separate model, and the
    sequence-parallel path. The backend reads speech from WAV at any rate and resamples it to 16 kHz (the reference
    resamples with librosa). A request's width and height bound the area, a missing one being `generate.py`'s 1280 or
    720. An area under 64 × 64, a segment length that is no positive multiple of 4, and a segment count below 1 are
    refused before a stage loads.
- Wan 2.2 S2V LoRA fine-tuning (`NFKMLXWanS2VGenerator.fineTune`, `NFKMLXWanS2VTraining.swift`) — DiffSynth-Studio's
  recipe (1e8ae1d, `lora/Wan2.2-S2V-14B.sh`): `NFKMLXWanTrainingPreset.diffSynth` (an index uniform over the shift-5
  table, its Gaussian loss weight, AdamW at 1e-4), rank 32 at alpha 32 on `q,k,v,o,ffn.0,ffn.2`. PEFT's name match
  takes both attentions and the feed-forward of every block and the audio injector's four projections. The
  example (`trainingExample(video:prompt:audio:pose:)`) is what `WanVideoUnit_S2V` and
  `WanVideoUnit_ImageEmbedderFused` leave: the clip's latents with its first frame, the reference image, kept
  clean (`first_frame_latents`) and left out of the loss; the speech's first segment of buckets; the blank motion
  clip dropped; and a pose video's latents where given. The loss runs the transformer as `model_fn_wans2v` does.
  Measured (`run_reference.py wan_s2v_lora_diffsynth`, wantrain-diffsynth env, DiffSynth's own `WanS2VModel` over
  the test-dev weights under its LoRA, `FlowMatchSFTLoss` over `model_fn_wan_video`): prediction
  0.9999999999999570, loss 4.2902217 against 4.2902217, and the lowest adapter gradient cosine 0.999999999862 over
  the 28 adapters (2 blocks × 10, 2 audio injectors × 4).
  `testS2VTrainsSavesAndReloadsThroughItsFactory` trains on an example the generator builds, saves in DiffSynth's
  layout (the release's names, `.default`, the scale in the up projection), merges back into a fresh network from
  the factory (`NFKMLXWanLoRA.merge(adapterURL:into:)`, 28 layers), and loads through `addAdapter(at:scale:)`.
- `NFKMLXWanDancerGenerator` (`@objc`) — Wan-Dancer-14B (`Wan-AI/Wan-Dancer-14B` @85ce88dd, Apache-2.0),
  music-to-dance: a reference image of a dancer dancing to a music track. Measured at reference parity against
  Wan-Video/Wan-Dancer's own pipeline (e6c87a9, a DiffSynth-Studio fork). The release is the original layout beside
  two transformers: umT5, `Wan2.1_VAE.pth`, open-clip's `models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth`
  (float32, 4.8 GB, the vision tower read), and `global_model.safetensors` and `local_model.safetensors` (34.5 GB
  each at bfloat16) under one `config.json`. The defaults are the released scripts': 720 × 1280 clips of 149 frames,
  48 global and 24 local steps of DiffSynth-Studio's flow match at shift 5 (`sigma_min` 0, `extra_one_step`),
  guidance 5 with the unconditional pass skipping block 9 (`enable_skip_layer`), and the scripts' negative prompt.
  A size rounds up to the 16-pixel grid. A rounded size whose (width ÷ 16) × (height ÷ 16) is not a multiple of 8
  (720 × 1264) is refused before a stage loads, since the music injection splits each latent frame into eight groups.
  - **The two stages** follow `gen_video_global.py` and `gen_video_local.py`. The global stage plans one 149-frame
    clip over the whole track at `30 / round(T / 149)` frames a second, the reference image its first keyframe, its
    prompt ending `帧率是<fps:.4f>`, and decodes each latent frame alone (`enable_vae_decode_framewise`). The local
    stage renders the track in 149-frame segments at 30 frames a second: each segment's keyframes are the global
    frames `process_global_video_firstlastframe` names (`total / N` frames apart, the last segment's final frame,
    each segment's last frame the next one's first), its music the segment's clip as `get_music_clip_149f` cuts it
    (written and read as 16-bit PCM, `floor(x · 32768)` as libsndfile converts), its prompt ending `, 帧率是30fps。`,
    its seed `10 · segment + seed`. The segments concatenate, trimmed to the track's container duration (to the
    hundredth, as ffmpeg reports it) less 0.2 s. The scripts' MP4 round trip of the global video is not modeled.
  - **The transformer** (`NFKMLXWanDancerNet`, `WanModel` with `dit_model_type=1`) is the Wan 2.1 I2V-14B block in
    the fork's layout (its RMS norm rounds before the scale) over a context of the reference image's projected CLIP
    tokens (`img_emb_refimage`), the first keyframe's (`img_emb`), and the text. The image-to-video cross-attention
    splits that context at token 257, so the reference image feeds the image branch and the keyframe's tokens join
    the text. The global stage reads its own patch embedding and head (`enable_unimodel`) and spreads its rotary
    frames `30 / (fps + 1e-6)` apart by interpolating the complex128 rotary rows (`get_single_freqs`). The music
    encoder (`music_projection`, two pre-norm `MusicEncoderLayer`s whose query and key inputs are rotated before
    torch's `MultiheadAttention` projects them) reads the 35 features; its output is interpolated bilinearly to
    149 × 4800 and then to eight tokens a latent frame at the model width. After each of the eight injected blocks,
    each group of `h·w/8` tokens attends to one music token, so the injector adds that token's projected value.
  - **The sequence-parallel path.** The released scripts run eight-way Ulysses sequence parallelism, and
    `model_fn_wan_video` reads the world size only on that path. Each rank encodes its eighth of the music
    features (truncated to a multiple of eight), which changes the encoder's result; `musicEncoderSpans` (8)
    reproduces it. Every other split (the attention, the tokens, the music injection) computes what one process
    computes.
  - **The music front end** (`NFKMLXWanDancerMusic`) ports `get_music_base_feature` under librosa 0.10.2: the onset
    envelope, 20 MFCCs, CENS chroma over a 252-bin constant-Q transform at the estimated tuning, the onset peaks,
    and the dynamic-programming beats from a tempo prior read off a 22050 Hz load, all computed as though the
    15360 Hz samples were at 22050 Hz, as the reference computes them. librosa resamples with soxr; this resamples
    with SciPy's `resample_poly`. Music at 15360 Hz loads without a resample; the chroma differs by the octave
    decimation alone. Against librosa with the polyphase decimation: mel 1.0000000000001592, envelope
    0.9999999999999877, MFCC 0.9999999999999947, CQT 0.9999999999999410, chroma 1.0000000000000000, the tuning
    equal, and every onset and beat exact (40 and 19). Against librosa's own soxr path: chroma 0.9999923753114697,
    every other feature as above. Measured on the reference's own tracks, replacing soxr in the load as well costs
    the MFCCs 0.9988 to 0.9995 and up to 2 onsets and 2 beats.
  - **Measured on a test-dev release** (`Tools/wan-dancer-testdev/make_testdev.py`): the release's `config.json` at 48
    wide over 2 heads and 28 blocks (so every injector and block 9 exist), ffn 96, text 32; umT5 at 32 wide over the
    released vocabulary; the Wan 2.1 autoencoder at its released width; CLIP's vision tower at its released width
    over 3 blocks. `run_reference.py wan_dancer_pipeline` (the `wandancer` env, `dancer_oracles.pipeline`) runs the
    fork's `WanVideoPipeline.__call__` unchanged, one global and one local call at 3 steps, 17 frames, 256 × 448,
    on the sequence-parallel path in a world of one. Results, global then local:
    - prompt features 0.9999999999998900 and 0.9999999999998799;
    - keyframe CLIP 0.9999999999954577 and 0.9999999999953713, reference CLIP 0.9999999999954577 in both;
    - the keyframe condition 0.9999999999948832 and 0.9999999999954617;
    - music tokens 0.9999999999999976 and 0.9999999999999941;
    - the first step's two calls 0.9999999999998230 / 0.9999999999998480 and 0.9999999999997364 / 0.9999999999997790;
    - the final latents 0.9999999999996806 and 0.9999999999996153;
    - the decoded clip 0.9999999999687290 (frame by frame) and 0.9999999999652606 (in DiffSynth-Studio's tiles,
      clamped after blending).

    The local stage's planning is exact against the script's own functions (`run_reference.py wan_dancer_planning`):
    the keyframe masks of six track lengths and the music clips of three tracks. Both released transformers are held
    by shape (`testBothReleasedTransformersMatchTheLoader`, `IK_SHAPES_ROOT` `wan-dancer-14b-global` and `-local`):
    1424 tensors each, none missing, unconsumed, or mismatched. The generator gives the reference's latents through
    every residency (0.9999999999996153): a staged load and a streamed block compute exactly as held ones, and an
    8-bit pack of each block's feed-forward output (32-wide groups, the widest the test-dev's 48 width admits)
    holds 0.9999999999513278. No released-weight run: the release is 85 GB.
  - Runtime: staged residency (umT5, then each transformer with the autoencoder, the CLIP tower one copy both
    stages read). A streamed transformer reads the blocks the plan cannot hold from its release file on every pass,
    and `quantizationBits` 2 to 8 packs the blocks' linear layers as each loads. Precision is `.checkpoint` or
    `.float32`, and umT5 widens to float32 where the plan affords it. The music features reach the model at the
    bfloat16 the scripts hand them over at. No key-value cache, draft, or streamed partial output; the backend
    reports progress per request. The backend returns the video without the music.
- Wan-Dancer LoRA fine-tuning (`NFKMLXWanDancerGenerator.fineTune`, `NFKMLXWanDancerTraining.swift`) —
  DiffSynth-Studio's own Wan-Dancer recipe (1e8ae1d, `lora/Wan-Dancer-14B-local.sh` and `-global.sh`, its
  `wantodance` modules in `wan_video_dit.py` and `model_fn_wan_video`): `NFKMLXWanTrainingPreset.diffSynth` at rank 32
  and alpha 32 on `q,k,v,o,ffn.0,ffn.2`, which PEFT's name match takes to both attentions and the feed-forward of
  every block and the music injectors' four projections, each stage on its own transformer file. Wan-Video's fork
  publishes inference only. DiffSynth trains without sequence parallelism and in the eval mode `freeze_except`
  leaves the transformer in, so its music encoder reads the whole track in one span and drops nothing; the example
  (`trainingExample(video:prompt:clip:)`, the clip's latents with its keyframe condition, CLIP features, music, and
  frame rate) sets `musicEncoderSpans` to 1. Measured (`run_reference.py wan_dancer_lora_diffsynth`, the
  wantrain-diffsynth env, DiffSynth's own `WanModel` with its WanToDance modules over the test-dev weights under its
  LoRA, `FlowMatchSFTLoss` over its `model_fn_wan_video`): the local stage's prediction 0.9999999999997966, loss
  0.16400957 against 0.16400956, the lowest adapter gradient cosine 0.999999999999; the global stage's prediction
  0.9999999999998244, loss 1.8738124 against 1.8738124, the lowest gradient cosine 0.999999999998; 312 adapters each
  (28 blocks × 10, 8 injectors × 4).
  `testTheTransformerTrainsSavesAndReloadsThroughItsFactory` trains on an example the generator builds, saves in
  DiffSynth's layout, merges back into a fresh network (312 layers), and loads through `addAdapter(at:scale:global:)`.
- `NFKMLXSkyReelsV2Generator` (`@objc`) — SkyReels V2 diffusion forcing (`Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers`
  @958acd63, `-14B-540P-Diffusers` @34d48e43, `-14B-720P-Diffusers` @3d2ebd78, the Skywork Community License),
  registered as `skyreels-v2-df`, `skyreels-v2-df-14b-540p`, and `skyreels-v2-df-14b-720p`. Measured at reference parity
  against diffusers' `SkyReelsV2DiffusionForcingPipeline`, `…ImageToVideoPipeline`, and `…VideoToVideoPipeline`. A
  release is the diffusers Wan layout with every weight at float32 (29 GB for 1.3B, 80 GB for each 14B); the 1.3B
  transformer reads the clip's frame rate (`inject_sample_info`), the 14B ones do not. The defaults are diffusers':
  50 UniPC steps, guidance 6 (5 from an image), and the shift SkyReels recommends, 8 (5 from an image), in place of
  the release scheduler's 1. The clip size, length, and window follow `NFKMLXSkyReelsV2Variant`: 960 × 544 and 97
  frames at `resolution540P`, 1280 × 720 and 121 frames at `resolution720P` (`generate_video_df.py`'s `--resolution`
  sizes, the README's `base_num_frames`). The 540P and 720P releases store the same configuration files, so a
  directory factory takes the variant (`generatorWithDirectoryURL:variant:residency:error:` and its precision peer,
  540P where none is named); the download factories take it too (`generatorWithVariant:repo:…`, the release's
  repository where `repo` is nil), the variant-less ones read it from the repository they name, and `register()` and
  the option registrations register each release's name at its resolution.
  - **Diffusion forcing.** Every latent frame steps on its own UniPC scheduler over the frames the timestep matrix
    (`generate_timestep_matrix`, `NFKSkyReelsTimestepMatrix`) names at each iteration. `arStep` 0 steps every frame
    together; above 0 the frames step in a staggered wave of `causalBlockSize`-frame blocks. A `causalBlockSize` above
    1 makes the self-attention block-causal (each block attends its own and the earlier ones); at 1 the reference
    applies no mask. A clip longer than `baseFrames` grows window by window, each window reading the last
    `overlapHistory` frames of the one before as a clean prefix, which `addNoiseCondition` blends toward noise at that
    timestep. A first frame (and a last) or a video's tail enters as that prefix; a last image's latent frame leaves
    the result.
  - **The transformer** is `NFKMLXWanTransformerNet` with per-frame timesteps (`frameTimesteps`), the frame-rate class
    (`fps_embedding`, 16 frames a second one class and every other rate the other) added to the blocks' modulation
    and not the head's, and the block-causal mask. Its sinusoids are float64 (`get_1d_sincos_pos_embed_from_grid`).
    A backend request's fractional rate is written to the movie as given and reads the 16 class only at exactly 16.
  - **The pipelines' aliased sample.** The pipelines pass each frame's scheduler a view of the latents
    (`latents[:, :, idx]`) and assign the step's result into them, so UniPC's stored `last_sample` becomes the result
    wherever a step ran no corrector (each frame's first). The next corrector reads that result in place of the
    sample. `NFKMLXUniPCScheduler.lastSampleAliasesTheResult` reproduces it; without it the third call misses at
    0.99993 and the clips at 0.9998.
  - **Measured on a test-dev release** (`Tools/skyreels-v2-testdev/make_testdev.py`): the 1.3B release's layout, file
    names, key names, and stored types at a small geometry with seeded random weights. `run_reference.py
    skyreels_v2_pipeline` (the `wananimate` env) runs the three pipelines unchanged at float32, seven runs at 32 × 48:
    text, a staggered wave over 2-frame blocks, a long clip over three windows with prefix noise at frame rate 16, an
    image, a first and last image, a long clip from an image, and a video extension. Every guided call
    0.9999999999900424 or closer, the final latents 0.9999999999996002 or closer, the clips 0.9999999999989612 or
    closer, the prompt features 0.9999999999999111, and the timestep matrix exact over five settings. The three
    released transformers are held by shape (`IK_SHAPES_ROOT` `skyreels-v2-df-1.3b-540p`, `-14b-540p`, `-14b-720p`):
    830 and 1095 tensors, none missing, unconsumed, or mismatched. Every residency gives the held latents exactly; an
    8-bit pack (32-wide groups) holds 0.9999999988558955. No released-weight run: the smallest release is 29 GB.
  - Runtime: the residencies of a single-transformer Wan release (staged, streamed blocks, the precision ladder,
    `quantizationBits` 2 to 8 on the blocks' linear layers). No key-value cache or draft; the backend reports progress
    per request.
- SkyReels V2 LoRA fine-tuning (`NFKMLXSkyReelsV2Generator.fineTune`, `NFKMLXSkyReelsV2Training.swift`) — SkyReels
  publishes no trainer, so the recipe is finetrainers' Wan LoRA (`finetrainersPreset`, `NFKMLXWanTrainingPreset.finetrainers`:
  the logit-normal draw over the unshifted table, the posterior mean, the attention projections at rank and alpha 32)
  over SkyReels' own forward and the clip's frame-rate class. The per-frame noise levels SkyReels' own training draws
  have no published recipe to follow. Measured (`run_reference.py skyreels_v2_lora_finetrainers`, the
  wantrain-finetrainers env, `WanModelSpecification.forward` over the test-dev's own `SkyReelsV2Transformer3DModel`
  under peft LoRA at rank 4, alpha 8): at frame-rate class 1 the prediction 0.9999999999999649, loss 2.18006492 against
  2.18006492; at class 0 0.9999999999999718, loss 2.06521654 against 2.06521654; the lowest of the 32 adapter gradients
  0.999999999845. The other class moves the prediction to 0.999992, so the frame-rate path is measured. The saved file
  merges to 0.9999999999999667. `testTheTransformerTrainsSavesAndReloadsThroughItsFactory` trains on an example the
  generator builds, saves, and loads through `addAdapter(at:scale:)`.
- `NFKMLXSelfForcingGenerator` (`@objc`) — Self-Forcing (`gdhe17/Self-Forcing` @2f8b7792, Apache-2.0), registered as
  `self-forcing-dmd`: Wan 2.1 T2V 1.3B made causal and distilled to four steps by DMD. Measured at reference parity
  against guandeh17/Self-Forcing's `CausalInferencePipeline` (33593df) with `configs/self_forcing_dmd.yaml`. The release is
  `checkpoints/self_forcing_dmd.pt` (5.68 GB, a pickle archive of `generator_ema`, 825 tensors at float32 under the
  original Wan names) over `Wan-AI/Wan2.1-T2V-1.3B` @37ec5126 in the original layout (umT5 at bfloat16, the Wan 2.1
  autoencoder), read under `wan_models/Wan2.1-T2V-1.3B/` as the reference reads it or beside `checkpoints/` as a
  catalog download places it. CausVid is not ported: Self-Forcing supersedes it on the same base (decision
  2026-11-26).
  - **The sampler** (`NFKSelfForcingSampler`) denoises blocks of 3 latent frames over `warp_denoising_step`'s steps
    (entries 1000 − s of the flow schedule at shift 5, `sigma_min` 0, `extra_one_step`; 1000, 750, 500, 250 warp to
    1000, 937.5, 833.3, 625), each step's x0 `x − σ·v` noised to the next step's σ. After each block a pass at timestep 0
    over its x0 records the block's keys and values (`NFKMLXWanKeyValueCache`); the later blocks attend the cache
    ahead of their own tokens, and their rotary frames start at the cache's frame count. No guidance. The schedule is
    torch's float32 `linspace` (a fused multiply-add over the float32 step, rounded once), exact over 1000 entries. The
    reference fixes `frame_seq_length` at 1560 (480 × 832); the port places each frame by its own token count. The
    cache holds 32,760 tokens, which bounds a clip at 21 latent frames at 832 × 480 (`maximumLatentFrames`).
  - **Measured on a test-dev release** (`Tools/self-forcing-testdev/make_testdev.py`): the reference's working
    directory at a small geometry with seeded random weights (the generator and the base 48 wide over 2 heads and 2
    blocks, text 32; the teacher 64 wide over 3 blocks; umT5 32 wide over the released vocabulary; the autoencoder at
    its released width). `run_reference.py self_forcing_pipeline` (the `wans2v` env with omegaconf,
    `self_forcing_shims.py`) runs the pipeline unchanged at float32, overriding only the hardcoded positions and cache
    sizes: 9 latent frames at 32 × 48 over the four released steps, every step's x0 0.9999999999999816 or closer, the
    latents 0.9999999999999792, the clip 0.9999999999950675; 6 latent frames over steps 1000 and 600, x0
    0.9999999999999873 or closer, latents 0.9999999999999857, clip 0.9999999999955387; the prompt features
    0.999999999999873 and 0.9999999999999183. The released checkpoint's index matches the loader: 825 tensors, none
    missing, unconsumed, or mismatched. Every residency gives the held latents exactly; an 8-bit pack holds
    0.9999999991318186. No released-weight run yet: the release and its base are 17.6 GB.
  - Runtime: staged residency (umT5, then the generator with the autoencoder), umT5 widened to float32 where the plan
    affords it, `quantizationBits` 2 to 8 on the blocks' linear layers. Streamed blocks are unavailable: the checkpoint
    is a pickle archive, which the layer stream does not read, so `.streamed` holds the generator whole. The release has
    no experts, so `.paged` holds it as `.staged` does. The checkpoint is float32 and the reference runs it at bfloat16;
    the port holds float32 until a bfloat16 parity run is measured. The key-value cache is the model's own; no draft,
    and no streamed partial output (the blocks decode together at the end, as the reference decodes).
- Self-Forcing DMD distillation (`NFKMLXSelfForcingGenerator.distill`, `NFKMLXSelfForcingTraining.swift`) — the official
  trainer (`trainer/distillation.py`, `model/dmd.py`, `pipeline/self_forcing_training.py`), full weights. Every
  iteration the critic, initialized from Wan 2.1 T2V 1.3B, learns the flow of a rollout (`critic_loss`); every fifth
  the generator steps on `0.5 · mean((x − sg(x − grad))²)`, `grad` the critic's x0 less the teacher's x0 guided at 3,
  over the teacher's mean distance to the rollout (`generator_loss`). A rollout runs 21 latent frames block by block
  through the cache, every step outside the gradient but the one exit step, a single draw shared by every block; unlike
  inference, its context pass noises x0 at timestep 0's nearest table entry first. The score timestep is drawn in 0 to
  999, shifted by 5, clamped to 20 to 980; the critic and the teacher convert flow to x0 on their own shift-8 schedule
  (`WanDiffusionWrapper`'s `timestep_shift`), the noising on the generator's shift 5. Both networks step through
  `NFKMLXFineTune.run` under torch's AdamW at the configuration's rates (2e-6 and 4e-7), betas (0, 0.999), weight decay
  0.01, clipped to 10; the generator's EMA (0.99) starts at `ema_start_step`. The reference's rollout caches the
  cross-attention keys and values on its first call (`crossattn_cache`), so where that call is outside the gradient the
  text embedding and every cross-attention key, value, and key norm get no gradient, and torch's AdamW leaves them
  untouched; the port freezes them for that update. Measured (`run_reference.py self_forcing_dmd`, seven iterations
  over two prompts at 4 × 6, the EMA from iteration 2, every one of the 178 draws replayed): the worst relative loss
  5.3e-7, the final generator 0.9999999979865398, the critic 0.9999999999999809, the EMA 0.9999999983080121 (each the
  worst tensor), and the ungraded parameters exactly the reference's. `saveCheckpoint(generator:ema:to:)` writes the
  reference's names (`generator.model.`, `generator_ema.model.`) as safetensors, and
  `testTheDistilledGeneratorSavesAndReloadsThroughItsFactory` reloads the average through
  `generator(checkpointURL:baseDirectoryURL:residency:precision:quantizationBits:)`. A step at the released geometry
  holds the 14B teacher, the critic, and the generator; its memory is unmeasured. VideoX-Fun's `wan2.1_self_forcing`
  scripts distill from a 14B teacher as well and are not a second recipe.
- `NFKMLXKreaRealtimeGenerator` (`@objc`) — Krea Realtime 14B (`krea/krea-realtime-video` @9a2ceea2, Apache-2.0),
  registered as `krea-realtime-14b`: Wan 2.1 T2V 14B made causal and distilled to four steps with Self-Forcing.
  Measured at reference parity against the release's own modular blocks (`WanRTBlocks`, its `modular_blocks.py`,
  `before_denoise.py`, `denoise.py`, `decoders.py`, `encoders.py`, and `transformer/causal_model.py`) called once per
  block with a carried `PipelineState`, as its README streams a clip. The release is `transformer/` (`CausalWanModel`,
  1095 tensors under the original Wan names in three shards, 28.6 GB at float16) or the same weights as one file under
  `model.` (`krea-realtime-video-14b.safetensors`), and `modular_model_index.json` (`num_frames_per_block` 3,
  `kv_cache_num_frames` 3), over `Wan-AI/Wan2.1-T2V-14B-Diffusers`'s `text_encoder/`, `tokenizer/`, and `vae/`. The
  model card's "KV cache attention bias" is in neither released codebase. krea-ai/realtime-video (acf4b7b, the
  inference server and Krea's training code) is CC BY-NC-SA 4.0 and is not a reference here.
  - **The sampler** (`NFKKreaRealtimeSampler`) denoises blocks of 3 latent frames over `linspace(strength · 1000, 0,
    n)` truncated to whole steps, each read as entry 1000 − s of Self-Forcing's shift-5 table with 0 appended (four
    steps at strength 1 run 1000, 908.8, 714.0, and 0); each step's x0 `x − σ·v` is noised to the next step's σ. Before
    every block after the first the cache is emptied and rebuilt (`WanRTRecomputeKVCache`): a pass at timestep 0 over
    the last block's 3 latent frames, block-causal and at the rotary frames from 0. Once a block's worth has been
    generated, the first of those frames is replaced by the oldest of the last 9 decoded frames encoded again as an
    image's latent (the posterior mean, normalized). The block then denoises at the rotary frames after the context's.
    There is no context pass after a block, unlike Self-Forcing, and no guidance. Each block decodes as it is denoised,
    the decoder's causal cache carried across blocks (`NFKWanDecodeStream`), so the blocks decode as one clip; diffusers'
    `_decode` reads each call's first latent frame as a first chunk, which changes nothing in the Wan 2.1 autoencoder.
    Video to video encodes the source to the posterior mean and noises it to `latent · (1 − s) + noise · s` with `s`
    the first timestep over 1000. Streamed video to video (`NFKMLXKreaRealtimeSession.nextBlock(prompt:inputFrames:)`)
    keeps the last 24 input frames (`input_frames_cache`), encodes them together before each block, and noises the
    last 3 latent frames. A session takes a new prompt per block; the reference's cross-attention cache is reset by
    `update_prompt_embeds`, and the port computes the cross-attention keys on every pass. The cache never holds more
    than 6 frames, so a stream has no length bound.
  - **Reference traps**: the self-attention places cached frames by a fixed `frame_seqlen = 1560` (one 480 × 832 latent
    frame), which the oracle replaces with the grid's own count, the line the reference comments out;
    `CausalWanModel` ignores `text_dim` in a configuration, so the oracle sets the constructor's default to the
    test-dev's; the recompute's flex attention runs as torch attention over the dense mask `get_block_mask` states;
    the attention and the cross-attention fallback cast to bfloat16, replaced by float attention over copies of the
    keys and values; the re-encoded frame is cast with `.half()` for the release's float16 autoencoder, which the
    float32 oracle casts to the autoencoder's dtype; `input_frames_cache`'s default is one `deque(maxlen=24)` shared by
    every pipeline, so the oracle passes a fresh one; the sinusoid places its table on `torch.cuda.current_device()`.
  - **Measured on a test-dev release** (`Tools/krea-rt-testdev/make_testdev.py`, the release's layout beside the base's
    at a small geometry with seeded random weights: the transformer 48 wide over 2 heads and 2 blocks, text 32, at
    float16; umT5 32 wide over the released vocabulary; the autoencoder at a base width of 8). `run_reference.py
    krea_rt_pipeline` (the `videoxfun` env: diffusers 0.40 with ftfy; the `wans2v` env's huggingface_hub breaks
    diffusers' modular pipelines; `krea_rt_shims.py`) runs the blocks at float32 at 32 × 48. Text to video, 4 blocks over
    4 steps: every call 0.9999999999997414 or closer, the re-encoded frames 0.9999999999995492 or closer, every block's
    latent 0.9999999999999789 or closer, the clip 0.9999999999985849. Video to video, 3 blocks over 6 steps at 0.7:
    calls 0.9999999999996396, re-encoded frame 0.9999999999993835, blocks 0.9999999999999767, clip
    0.9999999999987537. Streamed, 3 blocks over 4 steps at 0.6 with 12 input frames a block: calls 0.9999999999997086,
    re-encoded frame 0.9999999999995598, blocks 0.9999999999999799, clip 0.999999999998838. Prompt features
    0.9999999999998349 or closer. The released shards' headers match the loader: 1095 tensors, none missing,
    unconsumed, or mismatched, and the single file's names map to the same modules. Every residency and the single
    file give the held latents exactly; an 8-bit pack holds 0.9999997879920534. No released-weight run yet: the
    transformer and its base are 51.8 GB.
  - Runtime: staged, streamed, and packed residencies (umT5, then the transformer with the autoencoder; the shards
    stream their blocks), umT5 widened to float32 where the plan affords it, the transformer at its stored float16 or
    widened to float32, `quantizationBits` 2 to 8 on the blocks' linear layers. A bfloat16 cast, which the README
    loads at, is not offered until a bfloat16 parity run is measured. The release has no experts, so `.paged` holds
    it as `.staged` does. A 32 GB machine streams the transformer (17.8 GB working set). Each block's frames are the
    streamed partial output: a session returns them as each block decodes. The key-value cache is the model's own; no
    draft.
- Krea Realtime LoRA fine-tuning (`NFKMLXKreaRealtimeGenerator.fineTune`, `NFKMLXKreaRealtimeTraining.swift`) —
  DiffSynth-Studio's `lora/krea-realtime-video.sh` (1e8ae1d), which trains the release as a plain Wan 2.1 `WanModel`
  over whole clips (no cache, no causal mask): `diffSynthPreset` (the shift-5 table's uniform index, its Gaussian loss
  weight, the posterior mean, `q,k,v,o,ffn.0,ffn.2` at rank 32, AdamW at 1e-4). The adapters load into the streaming
  sampler through `addAdapter(at:scale:)`. Measured (`run_reference.py krea_rt_lora_diffsynth`, the
  `wantrain-diffsynth` env, DiffSynth's `WanModel` loaded from the test-dev's single file through its own
  `WanVideoDiTStateDictConverter`, rank 4, alpha 8): prediction 0.9999999999999559, loss 1.4552835 against
  1.4552834, the lowest of the 40 adapter gradients 0.999999999977. `testTheTransformerTrainsSavesAndReloadsThroughItsFactory`
  trains three steps, saves in DiffSynth's layout, merges the file into a fresh network, and applies it through the
  generator.
- `NFKMLXSkyReelsV3ReferenceGenerator` (`@objc`) — SkyReels V3 reference-to-video (`Skywork/SkyReels-V3-R2V-14B`
  @8df04fa9, Skywork Community License), registered as `skyreels-v3-r2v-14b`. Measured at reference parity against
  SkyReels-V3's own `WanSkyReelsA2WanT2VPipeline` (`skyreels_v3/pipelines/reference_to_video_pipeline.py`,
  SkyworkAI/SkyReels-V3). The release is the diffusers Wan layout; its transformer, under the class name
  `SkyReelsC1WanI2v3DModel` (the code's `SkyReelsA2WanI2v3DModel`), is diffusers' Wan 2.1 14B text-to-video
  transformer: 1095 tensors at bfloat16, 16 input channels, diffusers' float32 sinusoid and float64 rotary angles.
  The generator wraps `NFKMLXWanVideoGenerator` and its residencies.
  - **The sampler.** `ReferenceToVideoPipeline` replaces the release's scheduler (flow shift 3) with UniPC at a shift
    of 5, and runs 8 steps at guidance 1 and reference guidance 1, a distilled release's one pass a step. The clip's
    size is `get_height_width_from_image`'s: the entry of `ASPECT_RATIO_CONFIG[resolution]` (480P, 540P, 720P) whose
    height ÷ width is closest to the first reference's, the first of a tie, each side rounded down to a multiple of
    16. It runs `24 · seconds + 1` frames. Each reference is letterboxed onto white (`resize_ref_images`: PIL's Lanczos
    to fit with its aspect kept, centered), encoded as one frame, and read as a sample of the posterior, which the
    pipeline draws from its generator after the starting noise (`retrieve_latents`' `sample` mode), normalized. The
    references fill four latent frames (`MAX_ALLOWED_REF_IMG_LENGTH`, zeros after the images) after the clip's latent
    frames on the frame axis, and the clip's frames of the prediction step UniPC. With guidance above 1, a pass with the
    negative prompt and one with the negative prompt and zeroed references join the guided one:
    `u₀ + s_ref · (u₁ − u₀) + s · (c − u₁)`.
  - **Measured on a test-dev release** (`Tools/skyreels-v3-testdev/make_testdev.py`: the release's layout with the
    transformer 48 wide over 2 heads and 2 blocks at bfloat16, umT5 32 wide, the autoencoder at a base width of 8).
    `run_reference.py skyreels_v3_r2v_pipeline` (the `videoxfun` env; the pipeline module is loaded without the
    package's other pipelines, its CUDA execution device answered with the CPU, PyAV stubbed for the unread video
    readers) at float32, 9 frames at 32 × 48. Two references over four unguided steps: every step 0.9999999999983722
    or closer, latent 0.9999999999999547, clip 0.999999999999487. One reference over three steps at guidance 3 and 2:
    every combined step 0.9999999999975572 or closer, latent 0.9999999999998179, clip 0.9999999999993936. Prompt
    features 0.9999999999999064 or closer; the conditions 0.999999999999985 or closer; the letterboxed references
    byte-exact; the size picks exact for twelve shapes at each resolution. The released headers match the loader:
    1095 tensors, none missing, unconsumed, or mismatched. No released-weight run yet: the release is 51.8 GB.
  - Runtime: the Wan generator's staged, streamed, and packed residencies, umT5 widened where the plan affords it, the
    transformer at its stored bfloat16 or widened to float32, `quantizationBits` 2 to 8. A 32 GB machine streams the
    transformer (17.8 GB working set). No draft or cache. The backend reads one to four references in all from
    `NFKInputImage`, then `NFKInputImages`. The three SkyReels V3 backends refuse a `resolution` that is not one of
    their size tables' names (`requestedResolution(_:current:sizes:)`).
  - Customization: finetrainers' Wan LoRA recipe (`finetrainersPreset`) over the transformer, whose objective
    `wan_lora_finetrainers` holds for diffusers' Wan transformer; the clips train without reference frames, since
    SkyReels publishes no V3 trainer and no recipe defines the loss over them. Train, save, and reload through the
    factory (`testTheTransformerTrainsSavesAndReloadsThroughItsFactory`, the reloaded prediction 0.99999088 of the trained
    one at bfloat16).
- `NFKMLXSkyReelsV3ExtensionGenerator` (`@objc`) — SkyReels V3 video extension (`Skywork/SkyReels-V3-V2V-14B` @68def611,
  Skywork Community License), registered as `skyreels-v3-v2v-14b`. Measured at reference parity against SkyReels-V3's
  own `SingleShotExtensionPipeline` and `ShotSwitchingExtensionPipeline` (`skyreels_v3/pipelines/`,
  SkyworkAI/SkyReels-V3). The release is the original Wan layout: `transformer/` (single shot) and `shot_transformer/`
  (shot switching), each one bfloat16 file of 1095 tensors under the original names, `Wan2.1_VAE.pth`,
  `models_t5_umt5-xxl-enc-bf16.pth`, and `google/umt5-xxl/`; its root `model.safetensors.index.json` names shards the
  release does not hold, and the loader does not read it. Each transformer is SkyReels' copy of `WanModel` at Wan 2.1 14B
  text-to-video geometry: per-frame modulation (each latent frame its own timestep, the head's too), the float64
  sinusoid, and rotary angles formed in float32 (`rope_params` casts the exponents to float32, where the original
  forms them in float64), which `NFKMLXWanConfiguration.formsRotaryAnglesInFloat64` states. The two transformers share
  the autoencoder; each loads with it as its mode runs (`NFKMLXSkyReelsV3ExtensionMode`).
  - **The samplers.** Both run 8 steps of the original flow UniPC (`FlowUniPCMultistepScheduler`, built at shift 1 and
    stepped at 8) with guidance 1. The source's last frames are read as bytes `u / 127.5 − 1`, resized (torch's
    `nearest`, `⌊i · in / out⌋` in float32) to the closest of `ASPECT_RATIO_CONFIG[resolution]` to the source's
    height ÷ width, each side rounded down to a multiple of 16, and encoded to the autoencoder's normalized mean; the
    condition's latent frames run at timestep 0.
    - Single shot (5 to 30 seconds): rolls of 5 seconds and the remainder (`split_m_n`), each of `6 · seconds` latent
      frames moved to keep the condition and the clip a whole number of 8 latent frames (`padding_frames` carried
      between rolls). The last 25 frames lead the roll's latent frames into the transformer; the prediction's clip
      frames step UniPC; the condition and the clip decode together, the frames are cut to bytes by truncation
      (numpy's `uint8`), and the roll keeps the frames after the first 25. The next roll's condition is the last 25 of
      them. Each roll draws its noise from a generator seeded anew with the same seed.
    - Shot switching (2 to 5 seconds, `24 · seconds + 1` frames): the last 9, 17, 25, or 33 frames
      (`SHOT_NUM_CONDITION_FRAMES_MAP`) follow the new shot's latent frames as a context whose rotary frames start at
      1024, and the prediction leaves them out (the transformer's list input); the shot decodes alone.
    - Guidance above 1 adds a pass with the negative prompt, `u + s · (c − u)`.
    Both pipelines read a source of more frames than the condition, since `get_prefix_and_raw_video` stacks the frames
    before it.
  - **Reference traps**: the transformer's `forward` reads `x.device` before it tests that `x` is a tensor, which fails
    for the shot transformer's list input unless `block_offload` (the `low_vram` path, which moves every module to
    CUDA) is set, so the oracle tests the type first; `WanModel` keeps `text_dim` out of its configuration, so the oracle builds it with the
    test-dev's; `T5EncoderModel` builds umT5-XXL's geometry and moves its mask to CUDA, `_video_vae` fixes the
    autoencoder's width at 96, and the pipelines' constructors load from CUDA, so the oracle builds the components and
    the pipelines over them; `attention`'s SDPA path casts the queries, keys, and values to bfloat16 and each block
    returns `x.to(torch.bfloat16)`, the CUDA deployment's half-precision placements, which the float32 oracle runs at
    float32.
  - **Measured on a test-dev release** (`Tools/skyreels-v3-v2v-testdev/make_testdev.py`: the release's layout with both
    transformers 48 wide over 2 heads and 2 blocks at bfloat16, text 32; umT5 32 wide over the released vocabulary; the
    autoencoder at its released width). `run_reference.py skyreels_v3_v2v_pipeline` (the `videoxfun` env) at float32,
    32 × 48 from seeded 40 × 60 sources. Results:
    - single shot, 7 seconds in two rolls (33 and 9 latent frames) of 8 steps: every step 0.9999999999995433 or closer,
      the latents 0.9999999999999463 or closer, the first roll's condition 0.9999999999951634, the first roll's clip
      0.999999989887322;
    - shot switch, 2 seconds over 8 steps: every step 0.9999999999998757 or closer, condition 0.9999999999968434, latent
      0.9999999999999813, clip 0.9999999916621404;
    - guided shot switch, 3 steps at guidance 3: every combined step 0.9999999999988392 or closer, condition
      0.9999999999967719, latent 0.9999999999999098, clip 0.9999999925340398;
    - prompt features 0.9999999999998732 or closer; the roll plan and the nearest resize's rows exact.

    The clips are bytes cut by truncation, so a value within its rounding of a boundary turns a byte: 87 and 79 of
    225,792 bytes are one apart in the shot switches, none more. The single shot's second roll reads the first roll's
    last 25 frames as bytes, so a turned byte enters its condition (0.9999999625010482 from the port's own frames,
    0.9999999999946387 from the reference's) and the whole clip has 4537 of 774,144 bytes one apart (0.999999869197415),
    none more. Both released transformers match the loader by their headers: 1095 tensors each, none missing,
    unconsumed, or mismatched. No released-weight run yet: the release is 69 GB.
  - Runtime: staged residency (umT5, then the mode's transformer with the autoencoder), umT5 widened to float32 where the
    plan affords it, the transformers at their stored bfloat16 or widened to float32, streamed blocks, and
    `quantizationBits` 2 to 8 on the blocks' linear layers. A 32 GB machine streams the transformer (18.0 GB working
    set). No draft or cache.
  - Customization: DiffSynth-Studio's Wan 2.1 LoRA recipe (`diffSynthPreset`) over either transformer, the original
    `WanModel` DiffSynth trains under the original names, whose objective `wan_lora_diffsynth` holds; the clips train
    without condition frames, since SkyReels publishes no V3 trainer and no recipe defines the loss over them. Train,
    save, and reload through the factory for each transformer (`testEachTransformerTrainsSavesAndReloadsThroughItsFactory`,
    the reloaded prediction 0.9999999999999817 and 0.999999999999986 of the trained one at float32).
- `NFKMLXSkyReelsV3AvatarGenerator` (`@objc`) — SkyReels V3 talking avatar (`Skywork/SkyReels-V3-A2V-19B` @fdad4053,
  Skywork Community License), registered as `skyreels-v3-a2v-19b`. Measured at reference parity against SkyReels-V3's own
  `TalkingAvatarPipeline` and audio preprocessing (`skyreels_v3/pipelines/talking_avatar_pipeline.py`,
  `skyreels_v3/utils/avatar_preprocess.py`). The release is the original Wan layout at its root: `config.json` and four
  shards of the 19B transformer at bfloat16 (1633 tensors), `Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`,
  `models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth` at float16, `chinese-wav2vec2-base/`, and the tokenizers.
  - **The transformer** (`NFKMLXSkyReelsV3AvatarNet`, `transformer_a2v.py`, MultiTalk's architecture for one speaker) is
    Wan 2.1 14B image-to-video in the original names (Wan-Dancer's attention, image projection, and head) with an audio
    cross-attention in every block after the text and image cross-attention: the visual stream, layer-normalized
    (`norm_x`), queries the 32 audio tokens of its own latent frame (`SingleStreamAttention`, no query or key norm). The
    audio tokens come from `AudioProjModel`: the first frame's five wav2vec2 windows, and for each later latent frame its
    first video frame's leading three windows, one centre window of each middle frame, and the last frame's trailing
    three, flattened over the twelve hidden states and projected to 32 tokens of 768, layer-normalized. Rotary angles,
    the sinusoid, and the rotation run in float64.
  - **The speech** (`NFKMLXSkyReelsV3AvatarAudio`): 16 kHz mono loudness-normalized to −23 LUFS as pyloudnorm 0.2.0
    measures it (the K-weighting biquads of the RBJ cookbook, 400 ms blocks at 75 % overlap, the −70 LUFS and relative
    gates; silence beyond ±100 LUFS left as it is), then chinese-wav2vec2-base (no input normalization): its
    convolutional features interpolated linearly (align corners) to `ceil(seconds · 25)` frames before the feature
    projection, and every encoder layer's output, `[frames, 12, 768]`. Each video frame reads the five frames around it,
    clamped.
  - **The sampler** (`generate_video.py`'s settings: 81-frame clips, 4 steps, shift 11, text and audio guidance 1,
    5 motion and 12 dropped frames, at most 5000 frames). The portrait is resized (PIL bilinear) to cover the closest of
    `ASPECT_RATIO_627` (480P) or `ASPECT_RATIO_960` (720P) and center-cropped. The schedule is `linspace(1000, 1, steps)`
    and 0, shifted by `shift·t / (1 + (shift − 1)·t)`, stepped by Euler (`x − v · Δt / 1000`); guidance above 1 adds the
    passes without the text and without the speech (zeros through the projection). Each clip's condition is the mask
    (1 over the leading and trailing frames) beside the latents of its leading frames, zeros, and its pseudo frames, and
    its CLIP features are the first leading frame's. A track shorter than a clip makes one clip of the portrait. A longer
    one is padded to whole segments with its last frames reversed; a reference clip of the portrait over the track's
    opening is filmed first, and its color-matched frames at `generate_idx` (the segment boundaries of the padded
    track, spread over the clip and rounded half to even) become the pseudo last five frames of the clips that follow.
    Each of those reads ``connectionPrompt`` and its stretch of the track, continues the last five frames of the one
    before (their two latent frames reset to each step's noise level, `(1 − t)·x + t·ε`, before the first step and
    after each), and drops its last 12 frames unless it is the last. Every clip is color-matched to the portrait in
    L*a*b* (kornia's `rgb_to_lab` and `lab_to_rgb`, each frame's channel mean and deviation moved to the portrait's)
    and cut to bytes by truncation.
  - **Reference traps**: `TalkingAvatarPipeline.__init__` loads every component to CUDA and the transformer at
    bfloat16, so the oracle builds the components (umT5 and CLIP at the test-dev's geometries through their factories) and
    the pipeline over them with the configuration's `param_dtype`, `clip_dtype`, and `t5_dtype` at float32;
    `flash_attention` and the SDPA fallback of `attention`, which casts to bfloat16, run as float SDPA; xfuser and
    torchao are stubbed; `generate_idx` reads the speech's padded length, not its real one.
  - **Measured on a test-dev release** (`Tools/skyreels-v3-a2v-testdev/make_testdev.py`: the release's layout with the
    transformer 48 wide over 2 heads and 2 blocks and its audio projection 32 wide over 4 tokens at bfloat16; CLIP's vision
    tower at its released width over 3 blocks; wav2vec2 at its released 768 × 12 with 32 convolutional channels; umT5 32
    wide; the autoencoder at its released width). `run_reference.py skyreels_v3_a2v_pipeline` (the `wans2v` env with
    kornia 0.9.2 and pyloudnorm 0.2.0) at float32, 32 × 48 from seeded 44 × 70 portraits and tone-and-noise speech,
    21-frame clips with 5 motion and 4 dropped frames. Results:
    - 2 s of speech (50 frames, padded to 57) over the reference clip and four clips of 2 steps: every step
      0.9999999999644641 or closer, the latents 0.999999999988803 or closer, the conditions 0.9999999999299694 or closer,
      CLIP 0.9999999997172659 or closer, the video 0.9999999914075083 with 69 of 230,400 bytes one apart;
    - 0.6 s (one clip) at text and audio guidance 2/1.5, 2/1, and 1/2 over 3, 2, and 2 steps: every combined step
      0.9999999999982814 or closer, latents 0.9999999999997864 or closer, the videos 0.9999999942517774 or closer with
      11, 5, and 14 of 69,120 bytes one apart;
    - the loudness within 1e-6 LU, the normalized speech 0.9999999999999936 or closer, the speech features
      0.9999999999993091 or closer, the prompt features 0.9999999999998809.

    The released headers match the loader: 1633 tensors, none missing, unconsumed, or mismatched. No released-weight run
    yet: the files the generator reads are 54.8 GB.
  - Runtime: staged residency (umT5, wav2vec2, then the transformer with the autoencoder and the CLIP tower), umT5 widened
    to float32 where the plan affords it, the transformer and CLIP at their stored types or widened to float32, streamed
    blocks, `quantizationBits` 2 to 8 on the blocks' linear layers. No draft or cache. The catalog's tiers plan the
    root-layout transformer as one staged stage (its layers are not listed), as they plan Wan 2.2 S2V's.
  - Customization: DiffSynth-Studio's Wan 2.1 LoRA recipe (`diffSynthPreset`) over the transformer's own forward, the
    objective `wan_lora_diffsynth` holding for the original `WanModel` it extends; peft's name match reaches the blocks'
    attentions and feed-forwards, not the audio cross-attention. Each example carries its first frame's condition and
    CLIP features and its speech windows. Train, save, and reload through the factory
    (`testTheTransformerTrainsSavesAndReloadsThroughItsFactory`, the reloaded prediction 0.9999999999999848 of the trained
    one at float32).
- `NFKMLXVJEPA2` (`@objc`) — V-JEPA 2 (`VJEPA2Model` and `VJEPA2ForVideoClassification`, Meta, MIT), a
  self-supervised video ViT that maps a clip to a per-token feature sequence for retrieval or as a video
  encoder for a vision-language model; the classification releases add an attentive pooler and a linear
  classifier. A 3D tubelet patch embedding (a `Conv3d` with kernel and stride `tubelet x patch x patch` =
  2 x 16 x 16 over `[B, T, H, W, C]`, flattened temporal-major then row-major) feeds the pre-norm blocks
  and a final layer norm. There is no class token and no learned position table; position enters only
  through a 3D rotary embedding on the queries and keys. The head dimension splits into temporal, height,
  and width bands of `2 * floor(floor(head_dim / 3) / 2)` channels each (20 for ViT-L, the rest
  unrotated), and each band rotates by the token's frame, row, or column index. The rotation is the
  reference's exact arithmetic: it pairs adjacent channels for the rotate but tiles the cosine and sine
  tables as two concatenated halves, so channel `k` is scaled by frequency `k mod (band / 2)`. Reading it
  as a standard interleaved rotation diverges. The pretraining predictor is dropped at load. The module
  keys mirror the checkpoint's `encoder.*` (a classification release nests it under `vjepa2.`, which the
  loader strips), so the loader only transposes the 5-D convolution weight (`[out, in, kT, kH, kW]` to
  MLX's `[out, kT, kH, kW, in]`).
- **The attentive pooler** (`pooler`, classification releases): `num_pooler_layers` (3) pre-norm
  self-attention layers over the encoder's tokens, then one learned query token cross-attends the
  normalized tokens (the query is not normalized, and there is no output projection, as in the
  reference's `CrossAttention`, whose `proj` is commented out), then an MLP; the linear `classifier`
  reads the query. `NFKMLXVJEPA2Net.classLogits`; the backend returns every class ranked under
  `NFKOutputClassifications`, labeled from `id2label`.
- **Consumer surface.** The `@objc` directory factory `backend(directoryURL:)` reads the release's
  `config.json` for the geometry and `video_preprocessor_config.json` for the resize; the backend embeds
  a video (`NFKInputVideo`) or an image (`NFKInputImage`, treated as a still frame the way the reference
  duplicates a sub-tubelet clip) into a mean-pooled feature vector under `NFKOutputEmbedding`. The video
  processor resizes the shortest edge to the release's `shortest_edge` (292 for a 256 crop, 438 for 384)
  and the long side to the same ratio truncated, as transformers' `get_resize_output_image_size` does,
  through torchvision's antialiased bilinear filter over the 8-bit frame (`NFKMLXPILResample`,
  `.torchvision`), center-crops, rescales to `0...1`, and applies the ImageNet normalization. A video
  reads its first `frames_per_clip` frames, as each model card reads `np.arange(0, frames_per_clip)`; a
  shorter clip repeats its last frame to a whole tubelet, and `frameLimit` bounds the frames decoded. Not registered, since the
  model loads a whole release directory (like Florence-2 and TrOCR).
- **Customization: probe** (the reference's own recipe). Meta's `evals/video_classification_frozen`
  freezes the encoder (`no_grad`) and trains an `AttentiveClassifier`, which is exactly the
  classification releases' `pooler` plus `classifier`. `NFKMLXVJEPA2.network(directoryURL:labels:)`
  builds the network: a release without a pooler gets a fresh one initialized as the reference's
  `AttentivePooler` (normal std 0.02 for every linear weight and the query, zero biases, each residual
  branch's last projection divided by `√(2·(i + 1))`, the cross-attention layer's by the last layer's
  factor); a classifier whose class count differs starts fresh; everything else loads.
  `NFKMLXVJEPA2Trainable` is `.probe` (pooler and classifier) or `.classifier`. `NFKMLXVJEPA2Objective`
  is `torch.nn.CrossEntropyLoss()`; the reference sums it over each clip's segments and views, and one
  view per example is the single-term case. `fineTune` runs the reference's `torch.optim.AdamW` with
  weight decay on every probe parameter and its `WarmupCosineLRSchedule` (no warm-up, a cosine to zero;
  `NFKMLXLearningRateSchedule.warmupCosine`, which steps before each update as the reference does). The
  reference sweeps twenty heads over five rates (5e-3 to 1e-4) and four weight decays (0.01 to 0.8) and
  keeps the best on validation; the defaults are the first, 5e-3 and 0.01. Its bfloat16 autocast is
  `precision: .bfloat16`, off by default. Its gradient scaler is not reproduced under bfloat16.
  `NFKMLXVJEPA2Processor.clip(frames:configuration:)` is the data adapter, and
  `NFKMLXVJEPA2.save(_:toDirectoryURL:)` writes a directory (`model.safetensors`, `config.json` with
  `id2label`, `video_preprocessor_config.json`) that the `@objc` `backendWithDirectoryURL:` loads.
  Measured against the reference's own code (`run_reference.py vjepa2_probe`, `IK_PARITY_VJEPA2_PROBE`,
  the reference files under `<validation root>/vjepa2-ref`): the loss on identical logits
  2.8547907 against 2.8547912; the schedule equal at every step, with and without a warm-up; and every
  fresh tensor's standard deviation within 2% of the reference's `AttentiveClassifier(depth=4)` at width
  512 (the query token within its 512-draw sampling error). `NFKMLXVJEPA2TrainingTests` holds the tiny
  fine-tune (the loss falls, the probe moves, the encoder does not) and the save and factory reload.
- **Parity.** Oracle: `run_reference.py vjepa2` (the `llm` env, transformers-native `VJEPA2Model`, or
  `VJEPA2ForVideoClassification` with its pooled output and logits recorded). Every release (the eight
  on the Hugging Face API, 2026-09-23) is at reference parity against its own record, and
  `testEveryOtherReleaseIsAtParity` also builds each through `backend(directoryURL:)`: the embedding has
  the hidden width, and a classifier ranks every class, most confident first, under its `id2label` name.

  | Release | Patch embedding | Middle block | Final features | Pooler | Logits |
  |---|---|---|---|---|---|
  | `vjepa2-vitl-fpc64-256` | 0.9999998 | 1.0000001 | 1.0000004 | | |
  | `vjepa2-vith-fpc64-256` | 0.99999994 | 0.99999994 | 1.0000002 | | |
  | `vjepa2-vitg-fpc64-256` | 1.0 | 1.0000001 | 0.99999917 | | |
  | `vjepa2-vitg-fpc64-384` | 0.99999964 | 0.9999997 | 1.0000005 | | |
  | `vjepa2-vitl-fpc16-256-ssv2` | 0.9999998 | 1.0000001 | 1.0000004 | 1.0000001 | 1.0000001 |
  | `vjepa2-vitl-fpc32-256-diving48` | 0.9999998 | 1.0000001 | 1.0000004 | 0.99999976 | 1.0000001 |
  | `vjepa2-vitg-fpc64-384-ssv2` | 0.99999964 | 0.9999997 | 1.0000005 | 1.0 | 0.9999999 |
  | `vjepa2-vitg-fpc32-384-diving48` | 0.99999964 | 0.9999997 | 1.0000005 | 1.0000001 | 0.99999994 |

  The 384 releases resize the shortest edge to 438, read from their `video_preprocessor_config.json`.
  A classifier's oracle peaks at 5.8 GB (ViT-g at 384) and runs in under 20 seconds on the CPU.
- `NFKMLXCosmosTokenizer` (`@objc`) — the Cosmos Tokenizer (NVIDIA; weights under the NVIDIA Open Model
  License, code Apache-2.0), all ten `nvidia/Cosmos-0.1-Tokenizer-*` releases, one per
  `NFKMLXCosmosTokenizerVariant`: continuous image CI8x8 / CI16x16, discrete image DI8x8 / DI16x16,
  continuous causal video CV4x8x8 / CV8x8x8 / CV8x16x16, discrete causal video DV4x8x8 / DV8x8x8 / DV8x16x16.
  Every variant patches its input with a two-level Haar wavelet (4× per side; a clip's first frame is
  repeated four times so it fills a temporal patch, and the inverse drops the copies), runs a 128-channel
  encoder, projects to a 16-channel latent or a six-channel FSQ input, and mirrors the path back. The
  image networks are Stable-Diffusion-style (32-group norm, one self-attention in the middle). The video
  networks factorize every convolution into a spatial `1×3×3` and a temporal `3×1×1` kernel padded toward
  the past by repeating the first frame, normalize each frame on its own (a one-group norm), and attend
  within each frame then causally over each position's frames, so frame `t` never reads a later one. A
  resampling level adds a strided convolution to an average pool of the same window, then a pointwise
  convolution; time doubles `t → 2t − 1`. The discrete variants bound each scalar with `tanh`, round it to
  one of 8, 8, 8, 5, 5, 5 levels (a 64,000-entry implicit codebook, no weights), and number a token
  mixed-radix. Five things the releases decide and no document states:
  - The releases are built by `nvidia-cosmos/cosmos-predict1`'s `tokenizer` package. The older
    `NVIDIA/Cosmos-Tokenizer` repository creates every resampling convolution, where the releases omit
    the ones a level does not use (a spatial-only level has no temporal convolution). The
    releases' `config.json` files are empty, so `NFKMLXCosmosTokenizerConfiguration.variant(_:)` fixes the
    geometry from the name and the tensors: patch 4 everywhere, a 256-wide encoder output for the discrete
    image tokenizers, and two levels on both halves of CV4x8x8.
  - The releases store the Haar taps as a persistent bfloat16 buffer (0.70703125 for 1/√2). A float32
    oracle that loaded it carried a 4e-4 error from the first convolution on, identically on the CPU
    and the GPU. The port and the oracle compute the taps; neither loads the stored copy.
  - For DI8x8, DV4x8x8, DV8x8x8, and DV8x16x16 the single `autoencoder.jit` holds different weights from
    the `encoder.jit` / `decoder.jit` pair (every tensor, up to 16% of one decoder tensor's norm); the
    other six are bit-identical. The factories take `autoencoder.jit`, so those four carry a second
    record.
  - A discrete tokenizer's tokens flip wherever a scalar sits within the arithmetic's error of a
    rounding boundary, and the releases put many there (DI8x8: 34 of 1,536 within 1e-3). NVIDIA's own
    graph at its stored bfloat16 agrees with the float32 tokens on 84–91% of positions. Token parity
    is therefore stated as the latent before rounding plus every token clear of a boundary, and at
    float32 every token of every record matches.
  - The shipped TorchScript graphs carry bfloat16 constants and run only at that precision, and CPU
    torch has no bfloat16 `avg_pool3d`; the oracle registers one for the process to run them.
  The loader reads the release's TorchScript directly through `NFKMLXWeights.loadCheckpoint` (no
  converter), converts bfloat16 to float32, transposes 4-D and 5-D convolutions, skips the stored
  derived constants, and verifies every built shape against the checkpoint. Reference parity against
  NVIDIA's own modules on the released weights, float32, seam by seam, on every variant (a 128×128
  photograph, and a 9-frame pan across it for the video variants): wavelet patch 0.999999999999999
  (image) / 0.999999999999838 (video); encoder output 0.9999999999961 or closer; continuous latents
  0.99999999999951 or closer and reconstructions 0.99999999999911 or closer; discrete input to FSQ
  0.9999999999952 or closer, every token equal, reference tokens decoded 0.99999999999818 or closer; the
  four differing `autoencoder.jit` files 0.9999999999960 or closer at every seam with every token equal.
  NVIDIA's shipped bfloat16 graphs agree with the float32 rebuild at their own floor (continuous latents
  0.99987–0.99998, every reconstruction 0.99997 or closer, the four combined discrete graphs
  0.998–0.9996 on their own flipped tokens). `@objc` factories: `backendWithVariant:weightsURL:error:`, the
  download `backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:` (the release's
  `autoencoder.jit`) and its `completionHandler:` peer, `tokenizerWithVariant:weightsURL:error:` and
  `tokenizerWithVariant:encoderWeightsURL:decoderWeightsURL:error:`, and `register()` (all ten under
  `cosmos-tokenizer-<variant>`). The backend reconstructs an image under `NFKInputImage` and, for a video
  variant, a clip under `NFKInputVideo`, padding and windowing as the reference does (space to a multiple
  of 16, frames to `1 + 8k` by repeating the ends, 17-frame windows). The latent or token grid reaches
  Objective-C as `NFKMLXCosmosTokenizerCode` (`codeForImage:error:`, `codeForFrames:error:`,
  `framesForCode:error:`). A code holds no padding, so `codeForImage:` and `codeForFrames:` refuse a frame
  whose sides are not multiples of the spatial compression, a video count off `1 + tk`, and frames of
  more than one size (`checkShape`); the reference's encoder takes those shapes as given, and only
  reconstruction pads. Customization ships in full (`NFKMLXCosmosTokenizerTraining.swift`): the
  reference's post-training objective, `NFKMLXCosmosTokenizerObjective` (L1 plus 0.1 × the layer-weighted
  L1 of VGG-16 features at `relu1_2` … `relu5_3`, `NFKMLXVGG16Features` over `timm/vgg16.tv_in1k`; the
  optional Gram term the reference leaves off for post-training ships too), measured against NVIDIA's own
  `ColorLoss` and `PerceptualLoss` on identical tensors (image color 0.15285844 vs 0.15285844, perceptual
  1.052784 vs 1.0527844, Gram 1.3198887 vs 1.3198897; a clip within 1e-5); `NFKMLXCosmosTokenizerTrainable`
  `.everything` (the reference's) or `.decoder` (the encoder frozen, so every latent and token stays the
  release's, which a world model trained on the released latents needs); `fineTune` over `NFKMLXTrainer`
  with the reference's AdamW (1e-4, betas 0.5 / 0.999, weight decay 0.01, bias-corrected), its
  5,000-step linear warm-up (`WarmupLambdaLR`), and its global gradient-norm clip at 1
  (`GradClipCallback` in the `basic` callbacks). The reference's EMA of the trainable weights
  (`EMAModelTracker`, beta 0.9999, constant) is `weightAverageDecay`, off by default, since a run far
  shorter than the reference's ends near the weights it started from. The flow and consistency terms, which the reference disables for
  post-training, are not ported. Oracles: `run_reference.py cosmos_tokenizer` (a release directory named
  for its variant, or its `autoencoder.jit`) and `cosmos_tokenizer_loss` (the VGG-16 file), under the
  `llm` env with the `cosmos_predict1` sources pinned in the manifest.
