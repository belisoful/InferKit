<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX runtime gotchas

Hazards measured in this package against mlx-swift; the public catalogue is `Docs/mlx-runtime-hazards.md`.

- MLX runtime: MLX needs `default.metallib` whether or not anything runs on the GPU — the first
  stream request initializes the scheduler, which constructs the Metal device, so even
  `mlx_default_cpu_stream_new` throws without it (measured: a probe pinned to `Device(cpu, 0)` aborts
  with the library absent and runs convolutions and a full backend inference with it present). It is
  built and bundled by the **Xcode build system** (`mlx-swift_Cmlx.bundle/Contents/Resources/`), and
  by SwiftPM from Xcode 27 on. An earlier CLI `swift build`/`swift test` does not build it, so MLX
  array evaluation aborts under its `swift test`. Run MLX-eval tests there via
  `xcodebuild test -scheme InferKitMLX -destination 'platform=macOS' -skipPackagePluginValidation`
  (the `-skip…` flag gets past the unrelated `CudaBuild` plugin's validation). The matting round-trip
  tests auto-detect this: they skip when the test bundle is under `.build` and run under xcodebuild.
- A run without the library (`swift test` with the library files hidden) exits 0 with the MLX tests
  skipped. Three things end such a run, measured 2026-12-25 on e60451d2 (226 tests):
  - A test that builds a network, seeds `MLXRandom`, or reads a record before it asks for the library →
    the skip is the test's first statement.
  - A stored property of a test class that builds an `MLXArray` → XCTest creates an object for every
    test method when it lists them, so the property runs before any skip. Declare it `lazy var`.
  - A memory call in `tearDown` → `NFKMLXGPU`'s memory calls return without the library
    (`NFKMLXGPU.withMetalLibrary`); a direct `MLX.Memory` call does not.
- Two Metal libraries built from the same mlx-swift sources compute different numbers. Xcode 27's
  SwiftPM compiles mlx-swift's kernels as a package resource with Xcode's Metal defaults, which
  include fast math: its build description's `CompileMetalFile` commands pass
  `-fmetal-math-mode=fast -fmetal-math-fp32-functions=fast`. mlx's CMake build and mlx-swift's own
  Xcode project pass `-fno-fast-math`, and `Tools/mlx-metallib.sh` and
  `Tools/background-probe/build.sh` did until 2026-11-21. Every parity figure in this repository
  comes from SwiftPM's library.
- MLX's loader (`device.cpp`, `load_default_library`) takes `mlx.metallib` beside the binary MLX is
  linked into, then `Resources/mlx.metallib` beside it, before any `mlx-swift_Cmlx.bundle`. Under
  `swift test` that binary is the test bundle's executable, so a library copied into
  `<target>.xctest/Contents/MacOS` replaces the bundle's `default.metallib` with no message.
  Measured 2026-11-21 on main 6d8610ee with a hand-compiled `mlx.metallib` there:
  - `NFKMLXTrellisTests/testTextLargeMatchesReference` → `TRELLIS floor ss_latent` port 6.796e-11,
    ratio 2.02, and the test fails. SwiftPM's library gives 4.7746e-11, ratio 1.4225.
  - `NFKMLXHi3DGenTests/testBothSamplersMatchReferenceFromTheRecordedNoise` → structure sampling
    cosine 0.9999999999957779, under its bar of 0.999999999996, and the test fails. SwiftPM's
    library gives 0.999999999998655.
- `Tools/mlx-metallib-recipe.sh` holds SwiftPM's compile and link command lines, which both scripts
  source. Measured 2026-11-21 with mlx-swift 90194196, Metal 32023.921, and Xcode 27.0 (27A266a):
  - The recipe's library is byte-identical to SwiftPM's `default.metallib` (SHA-256 `282550b0…`).
  - The former recipe's library is `b3bb7c96…`. With its math flag swapped for SwiftPM's, it
    compiles AIR byte-identical to SwiftPM's for all ten kernels, so the math mode is its one
    compile difference. Its other flags (`-x metal`, `-I`, the warning suppressions,
    `-mmacosx-version-min=14.0`) change no byte.
  - Linking identical AIR with `xcrun metallib` instead of the `metal` driver SwiftPM uses gives
    another container (`da508fc4…`), so the recipe links with the driver.
  - The AIR embeds each source's path. A byte comparison holds only between builds from the same
    checkout path, so the script compiles from the kernels' physical path, as SwiftPM does.
  - The release configuration's Metal command lines are unrecorded. The script uses the same recipe
    there and compares the result with a release SwiftPM library when the build directory has one.
- `Tools/mlx-metallib.sh` guards the library a test run loads:
  - A test bundle's colocated `mlx.metallib` or `Resources/mlx.metallib` differs from its
    `default.metallib` → the script names the file and exits 1, which stops the
    `mlx-metallib.sh && swift test` chain. A byte-identical copy prints a note.
  - Every bundle carries `default.metallib` → it places nothing.
  - A bundle without one (an earlier SwiftPM's single `InferKitMLXPackageTests.xctest`) → it builds
    with the recipe and places `Contents/MacOS/mlx.metallib`. It refuses when the mlx-swift checkout
    is not the revision `Package.resolved` pins, when the checkout has local changes, and when the
    build directory holds a SwiftPM-built library the result differs from.
  - `--verify` rebuilds with the recipe and compares with SwiftPM's library; run it after a Metal
    toolchain or mlx-swift change. `--package <dir>` points the script at a mirror's package.
- An MLX error ends the process: mlx-swift's default handler calls `fatalError`, so an allocation past
  Metal's largest buffer (`[metal::malloc] Attempting to allocate … greater than the maximum allowed
  buffer size`) killed a whole server over one request. `NFKMLXErrorScope.run` installs mlx-swift's
  `withError` handler, task-local and synchronous on the calling thread, and throws
  `NFKMLXError.runtimeFailure`; `NFKMLXLifecycle.withState` runs every lifecycle body inside it. A failed
  evaluation leaves its arrays without values and an `item` read answers 0, so a loop reads
  `NFKMLXErrorScope.hasFailed` after each evaluation and stops: the language loop checks after each
  sample, the speculative loop in `emit`, and prefill between passes. The size check runs before any
  allocation, and a later evaluation in the same process computes correctly
  (`testAnMLXErrorInARunThrowsAndTheNextRunComputes`). Loading is outside the scope on purpose, since a
  load that continued past an error would hold weights without values. Every run takes the scope, however
  the backend was built and whichever form runs it:
  - A backend's `runInference(for:)` enters `NFKMLXErrorScope.run` itself and keeps its work in a private
    `compute(_:)`, so a backend from a synchronous factory, outside any lifecycle, throws too. A new backend
    follows that form.
  - A job goes through `NFKMLXRunScope.submit { … }`, which enters the scope on its background task and
    finishes the job once the scope has returned. A job body that called `job.finish(with:)` inside the scope
    would report a result computed from arrays without values. A job that reports progress itself wraps its
    run in `NFKMLXErrorScope.run` and finishes after it (`NFKMLXGenerationJob.submit`, Whisper, Gemma 3,
    Gemma 3n, Phi-4-MM, Music 3).
  - `NFKMLXReloadableBackend`'s job runs a held backend without a job form inside the scope.
  - The scope is task-local. Work a run starts on another task or a dispatch queue is outside it.
  The Granite and DeepSeek loops stop at a failure and drop the conversation's kept prefill. The job forms
  are held by `testAnMLXErrorInAJobFailsTheJobAndTheNextJobComputes` and
  `testAnMLXErrorInAWrappedBackendsJobFailsTheJob`.
- Runtime hazards are catalogued publicly in `Docs/mlx-runtime-hazards.md`, with an executable
  probe for each in `NFKMLXRuntimeHazardTests`. Four hazards reported elsewhere against mlx-swift
  0.31.6 — the fused attention dropping the cached tail at query length 1, `MLXFast.RoPE` disagreeing
  at `T == 1`, subscript-set through an optional property not persisting, and `eval` faulting on a
  fresh thread — were reduced and probed here and **none reproduces**, in float32 or bfloat16, at any
  cache length from 1 to 129. That is not proof the reports were wrong; it is proof this package's
  usage pattern is unaffected, which is the question a port needs answered. Re-run the probes after an
  mlx-swift bump.
- A quantized layer's `weight.dtype` is the packed storage type, `uint32`, not what the layer
  computes in. Aligning activations to it truncates them to integers, identically at every bit width,
  with no error. Read `scales.dtype`. And `QuantizedLinear` is a subclass of `Linear`, so
  `layer as? Linear` matches one without announcing it, which is a live hazard for any model surgery
  selecting by type. `NFKMLXLoRA.apply(to:)` rejects a quantized layer explicitly for that reason.
- Metal flushes subnormal floats to zero; the CPU stream keeps them. Measured:
  `MLXArray([1e-21]).square()` is `0.0` on the GPU and `1e-42` on the CPU, same machine, same process.
  Anything that squares small numbers — a norm, a variance, a cosine over tiny vectors — can read
  exactly zero. Reduce toward a magnitude the type holds comfortably, never away from one.
- A float type conversion keeps subnormals on the GPU. Converting every float32, bfloat16, and float16
  bit pattern to the other two types on both devices gives the same bits for every value but a NaN
  (2026-10-09). The GPU keeps a NaN a NaN and rewrites its sign and payload: a float32 NaN becomes
  bfloat16 `0x7FFF` on the GPU and `0x7FC0` on the CPU. A test that compares converted values bit
  for bit compares a NaN by being NaN.
- A lazy decode pins its sources and intermediates. `NFKMLXDeepSeek.dequantized` evaluates each
  entry as it is produced; returning lazy graphs would hold the whole shard's decode live at once, and
  for a block-scaled format the expanded scale array alone is the weight's full size.
- MLX reads a file only on the CPU stream (`Load::eval_gpu` throws on Metal). A release read lazily and
  converted in a model's first evaluation holds its reads and conversions together: Gemma 4 E2B's
  float32 load peaked at 23.6 GB that way and at 15.4 GB read group by group, each group read in one
  evaluation and widened in the next (`NFKMLXReleaseWeights.materializedArrays`). Measured in
  isolation, a GPU command buffer waiting up to 26 s on a CPU-stream input, with GPU work ahead of the
  wait or without, completes without a watchdog timeout. A whole release still does time out that way:
  Phi-4-multimodal's 9 GB bf16 decoder, read and formed in one evaluation, timed out once in 16 loads
  under the LMC lock (58 s into a load that otherwise takes 4 to 14 s), and read and formed one layer
  at a time it timed out in none (2026-11-19, `NFKMLXPhi4MM.decoderGroups`).
- Splitting a lazy computation into blocks bounds no memory unless each block is evaluated before the
  next: MLX schedules the graph as a whole. SAM 3's reference flash attention over 5,184 keys held
  +1.97 GB of float32 scores unsplit and +2.87 GB split into 512-row query blocks; evaluating each block
  in turn (`flashAttention(…, queryBlock:)`) took it to +0.88 GB, and splitting a layer's graph by
  evaluating after each layer moved nothing, since the peak sits inside one.
- **MLX orders its tape breadth first, so a long recurrence holds every step's state (2026-11-25).** `eval`
  builds its tape breadth first from the outputs (`eval_impl`, mlx `transforms.cpp`). A scan whose per-step
  outputs feed one `stacked` therefore runs every state step before any output reads them, and holds all L
  states at once. A slice shares its source's buffer, and a lazy slice that the forward does not evaluate keeps
  its source's graph alive until something reads it. Measured on the Mamba-2 mixer at a 4096-token prefill:
  - the written input `dt · outer(x, B)` formed for every position at once is `[L, heads, headDim, state]`
    float32: Nemotron Nano 2's one 21.1 GB buffer (4032 · 128 · 80 · 128 · 4 bytes)
  - every state held at once is as large again
  - a convolution cache kept as an unevaluated slice of its window holds the layer's whole input
    projection: 152 MB a layer in Codestral Mamba, 9.3 GB over its 64 layers. Qwen3.5's gated delta-rule cache
    held its evaluated window the same way: 32.6 MB a layer in the 9B, 780 MB over its 24 linear layers
  - a cached state that no output reads stays unevaluated and holds what it reads: under the reference
    arithmetic, Qwen3.5's state after the last chunk reads that chunk's slice of the chunked rule's decayed keys,
    so it holds the whole pass's (`heads × positions × keyWidth` float32 a layer) and the previous state until
    the next pass. A 2,048-position test layer held 4,365 KiB after its pass, and 140 KiB once its output
    depended on the state
  `depends(inputs:dependencies:)` orders the graph without an evaluation and holds under a gradient. Every 64
  steps the state depends on the window's outputs, and a layer's output depends on its cache's last inputs,
  kept as an exact copy (`x * 1`; MLX donates an input buffer only within 16 KB of the output's size), and in
  Qwen3.5 on its state as well. The values are unchanged. The six decoders' request peaks fell to 1.9 to
  2.4 GiB above their weights, and Qwen3.5 2B's and 9B's to 1.2 GiB (`hardware-and-model-sizing.md`,
  "Load overhead").
- **A computation split into pieces equals the whole only on the whole's kernels (2026-11-30).**
  `NFKMLXOrderedBlocks` runs a large computation as pieces ordered by `depends` (`ranges`, `concatenating`) or as
  overlapping row strips that keep their own rows (`rowStrips`). A piece rounds as the whole does only when MLX
  picks the same kernel for it:
  - MLX's GEMM changes tile shape at `batch · M · N ≥ 2^20` outputs (`GEMM_TPARAM_MACRO`, `matmul.cpp`), and the
    two shapes reduce K in different orders. `ranges(outputsPerItem:)` keeps a piece on the whole's side.
  - The Winograd 3×3 convolution (both channel counts multiples of 32, summing to at least 256, input of at
    least 4096 pixels) forms each 6×6 output tile from an 8×8 input tile from the padded origin. Its rounding
    carries every interior row of a tile into every output of that tile, so an output row reads up to 5 rows
    past its own in floating point, not 1. A strip's halo sums each convolution's `rowReach` at its own
    resolution, its start and halo are multiples of 6, and it holds at least 4096 pixels. The SwinIR and HAT
    tails missed by 1.6e-6 until the halo counted that reach.
  - MLX's fused attention takes head widths 64, 72, 80, 96, and 128; any other width runs unfused and holds the
    whole score matrix. `NFKReferenceRounding`'s float32 path splits such an attention into query-row pieces
    past `pieceBytes`.
  - A grouped 1-D convolution runs as an explicit GEMM over an unfolded copy of its input, kernel × channels
    values per output sample. Resemble Enhance's 12-tap depthwise resampling filters at twice the last block's
    rate took one anti-aliased activation of a 30 s clip 17.3 GB past its input, so its AMP layers run over
    time strips and the whole vocoder peaks at 9.08 GB.
  - A constant built on the CPU while the graph is built is held from then until its consumer runs. SwinIR built
    one 268 MB shift mask per shifted layer; at 1024² the L model held 27 of them. One mask now serves every layer.
  - Strips of one lazy graph are all encoded before the first command buffer completes, and MLX holds each
    Winograd convolution's transforms until then. Unevaluated strips held the whole map's transforms at once:
    the SD ×4 upscaler's 1024² upsampler convolution rose 14.4 GB above its input. `convolved` evaluates each
    strip, and the upscaler's largest UNet stage fell from 22.24 to 17.27 GB.
  - A group normalization's statistics over a 768-channel 1024² map held a transposed copy, the centered copy,
    and its square at once. Evaluating the mean first and reading a second transposed copy through `square`
    leaves one whole-size temporary (+3.22 GB against +6.44 GB), bit-identical. Splitting the statistics by
    group is not exact: under 32 rows MLX's row reduction moves from `row_reduce_simple` to
    `row_reduce_looped`.
- **A long lazy graph under a small buffer-cache cap can end in Metal's "Invalid Resource" (2026-12-05).**
  The video super-resolution clip's 30 SPyNet flows for 16 frames at 1280 × 720, built as one graph and
  evaluated once under a 256 MiB cache cap (`NFKMLXGPU.applyStandingLimits()`), failed within 7 s at 0.4 to
  0.6 GB active with `kIOGPUCommandBufferCallbackErrorInvalidResource`, with or without `depends` ordering.
  The same graph passed with the cache uncapped, and 4 frames passed capped. Evaluating each flow pair
  passed capped at a 1.5 GB peak, so `upscaleSequence` evaluates its flows for inference.
  This was measured on core 0.32.2, which has the fault below. Whether that fault caused this failure is not
  measured. Each flow network opens with a 7×7 convolution over 8 channels, which core 0.32.2 pads.
- **Core 0.32.2 frees the zero that pads a convolution's channels before the GPU reads it (2026-12-26).**
  MLX's GPU convolution pads its input channels to a multiple of 16 with a scalar zero. In
  `pad_in_channels_conv_2D_gpu` and `pad_and_slice_conv_3D_gpu` (`metal/conv.cpp`), core 0.32.2 never hands that
  scalar to the command encoder, so its buffer returns to MLX before the command buffer runs.
  ml-explore/mlx#4660 adds the two missing lines. Core 0.32.4 and 0.32.5 have them, read in the source.
  - **When it pads (read in 0.32.2 and 0.32.5, the same in both).** 2-D, and 1-D through it: one group, stride and
    input dilation 1, at least 256 output positions over the batch, a kernel area of at least 9, output channels
    at most 16 or a multiple of 16, and input channels above 4 that are no multiple of 16. The input gradient runs
    the same test with the channels swapped. 3-D: one group and input dilation 1, unless the input channels are a
    multiple of 16 and the output channels are at most 16 or a multiple of 16.
  - **With no buffer cache.** Under `MTL_DEBUG_LAYER=1`, an 8-channel plane and a 3-channel volume each end the
    process on core 0.32.2 ("command buffer references deallocated object"), and a 16-channel plane passes. With
    #4660 added to core 0.32.2 all three pass, and BasicVSR's release forward passed 10 of 10 without a cache.
  - **With a cache.** A scalar made meanwhile takes the buffer and becomes the padding, and nothing reports it. One
    thread making scalars after the convolution was queued: 1 of 20 wrong for the plane and for the volume. A
    second thread making scalars throughout: every round wrong in released SwinIR ×2 (30 of 30), its lightweight
    model (60 of 60), and MODNet (60 of 60). Both SwinIR models return 1.0 in every value, a white picture. MODNet
    differs in 691,200 of 2,764,800 values, by up to 0.266. Each model repeats the same wrong output, with no error.
    One model alone was right in 24 of 24 runs. With #4660, 36 of 36 runs were right and bit-equal.
  - **HAT was right in all 18 rounds beside that thread.** Its 180→64 convolution meets the padding conditions, and
    why it stayed right is not known. The reading does not show that HAT is safe on core 0.32.2.
  - **On core 0.32.5 (2026-12-26).** The three no-cache cases pass under `MTL_DEBUG_LAYER=1`, and BasicVSR's
    release training step runs 60 steps without a cache. SwinIR ×2 and its lightweight model return the bits core
    0.32.2 returns when it is right. MODNet moves by up to 1.6e-6 and HAT by up to 5.2e-6.
  - `NFKMLXPaddedConvolutionTests` holds the plane, the volume, and an input gradient to exact integers beside a
    second thread that makes scalars, with an unpadded plane as the control.
- Never pass `padding:` to an mlx-swift pooling layer. `Pool.callAsFunction` (mlx-swift 0.31.6)
  builds its pad widths as `[0, 0] + padding + [0, 0]`, two entries too many: a four-axis input gets the
  first four, so a 2-D pool pads width and channels instead of height and width. It raises nothing —
  the output shape is silently wrong, and the failure surfaces later as a channel mismatch reported
  against an innocent layer. Every `Pool` subclass (1-D/2-D/3-D, max and average) shares that
  initializer. Pool through `NFKMLXResample.maxPooled` / `.averagePooled`, which border the input
  explicitly and then window at padding zero. Pooling with no padding is unaffected.
- A size too large to run here is held to the module by shape, and the convention is fixed.
  `Tools/validation-assets/shapes.py <repo> <dir>` fetches a release's `config.json` and every
  tensor's shape from its safetensors headers by HTTP range request (no weights; about a megabyte for
  a 54 GB release) into `<validation root>/shapes/<name>/{shapes.json,config.json}`, and
  `IK_SHAPES_ROOT` in `~/.inferkit-validation.json` names that directory. `NFKMLXReleasedSizesTests`
  reads a release through `shapes(name)`, builds the module from the release's own config, and
  `assertStructure` compares `net.parameters().flattened()` — converted to the release's names and
  layouts (a 4-D convolution back to `[out, in, kH, kW]`, a transposed one to `[in, out, kH, kW]`) —
  against the inventory in both directions, reporting consumed / missing / mismatched / named-dropped /
  unaccounted, with a closure naming what the loader deliberately drops. Every structural row in
  `Docs/model-parity.md` reads 0 missing, 0 mismatched, 0 unaccounted; the manifest's `shapes` section
  lists the repositories captured. A structural pass is not a numeric one (the DeepSeek and Gemma 4
  lessons above), so a family's arithmetic rests on the size that is measured, and a checkpoint header
  captured by hand rather than by `shapes.py` is a record nobody can regenerate.
  Two defects in that script made hand capture look necessary, and both are fixed. `huggingface.co`
  advertises SIXTEEN IPv6 addresses ahead of its IPv4 ones; on a host with no IPv6 route Python tries
  each in turn and waits out the connect timeout on every one, so a request curl answers in under a
  second took 161 seconds and a 131-shard walk would have taken twelve hours. `shapes.py` now orders
  the IPv4 addresses first, which leaves an IPv6-only host working because the IPv6 addresses stay in
  the list behind them; the same walk then finishes in minutes. Separately, its retry wrapper caught
  `HTTPError` along with the connection errors, so the 404 that tells the script a release names its
  weights `diffusion_pytorch_model` rather than `model` became a fatal exit instead of the signal the
  caller reads: a diffusers component under a subfolder could not be captured at all. A status the
  server chose now propagates. Together they took SD3.5-large from "capture it with curl" to a
  `shapes.py` run that reproduces the stored inventory's 1227 tensors exactly.

  The same IPv6 stall reaches every other Hugging Face client on this host, and only `shapes.py` is
  patched. `hf download` (the `huggingface_hub` CLI) sat for two minutes on FLUX.2 [klein] 4B without
  writing a byte or logging a line, where `curl -4` fetched the same `config.json` in 0.25 seconds. A
  download that produces no files and no output is this, not a permissions or token problem. Give
  `curl` the `-4` flag for a release fetch, or expect the wait. Give it `-f` too: without it curl saves
  the server's error body (`Entry not found`, 15 bytes) under the requested name and exits 0, so a
  script that checks the exit code reports every missing file as fetched. Its sibling trap: `hf download` takes
  `--include` once per pattern, and several patterns after one flag are read as explicit FILENAMES,
  which it reports as "Ignoring `--include` since filenames have been explicitly set" before
  downloading nothing.
- A block shared between two references takes their epsilons with it. `NFKSDResnetBlock` serves both
  the Stable Diffusion UNet and the autoencoder, and hard-coded the UNet's `eps` of 1e-5; diffusers
  builds every AUTOENCODER block with `resnet_eps=1e-6`. Five shipped models decode through that
  block, and every one of their parity tests passed for months, because the error is RELATIVE: at the
  released 512-channel widths the gap between the two epsilons is nothing against the variance. A
  deliberately tiny FLUX.2 autoencoder configuration (8 and 16 channels, 4 groups) was the first
  geometry small enough to show it, at a decode cosine of 0.99996 where every neighboring seam read
  1e-9. Correcting it moved the FLUX.1 tiny VAE's latent from 0.99999985919 to 0.9999999999999535 —
  the recorded row had been reporting the bug. The epsilon is now the caller's, defaulting to the
  UNet's 1e-5 with the autoencoder's wrapper passing 1e-6, so no UNet behavior moves.
  Two lessons, both general. A constant that two references disagree about belongs in the caller, not
  in the shared type. And a parity suite that measures one regime will hold a relative error
  indefinitely: the released widths are the comfortable case, and the small configuration is the one
  that tests the arithmetic. Where a model ships only at large widths, measure a tiny one anyway.
- Python's `range(a, b)` yields nothing when `b < a`; Swift's `a ..< b` TRAPS. A loop transcribed
  literally from a reference therefore turns a silently-empty pass into a process kill, and because
  the trap is a precondition failure rather than a thrown error it takes the whole test binary down,
  so every later suite reports nothing. Found in the port of NumPy's `SeedSequence`, whose mixer folds
  leftover entropy with `for i_src in range(pool_size, len(entropy))` — empty for every seed that fits
  in the pool, which is all of them here, so `4 ..< 1` aborted the process during a net's init. Write
  `entropy.indices.dropFirst(4)`, or clamp the bound, wherever a reference loop's start can exceed its
  end. The same shape hides in slice bounds computed from a look-back window, a sequence length, or a
  rotary tail: any `a ..< b` whose operands are both derived quantities deserves the check.
- A top-k over scores that a RELU has flattened is full of exact ties, and `torch.topk` breaks them
  by an artifact of its partial sort rather than by a rule. Measured: five zeros at indices 0-4 with
  three larger values above, `topk(4)` keeps index 3 — neither the lowest tied index nor the highest,
  and no index order reproduces it in general. A port that selects by thresholding at the k-th value
  keeps EVERY tied entry instead of k of them, which is a different set and a different result. Found
  in DeepSeek V4.1's indexer, where a compressed position whose every head scores at or below zero
  gives exactly 0.0, so with two index heads about a quarter of the positions tie. Two conclusions:
  select by the k indices a partition returns rather than by a threshold, and pick an oracle
  configuration wide enough that the ties are not load-bearing — raising that oracle's index heads
  from 2 to 8 drops the tie probability to about 2^-8 and took the selection from eight differing
  queries to zero. Where a tie survives, say so: which member the reference keeps is its sort's
  behaviour, not the model's. It recurs per oracle, not per port: the SAME architecture's draft-stack
  oracle was still on two heads a day later and read 7e-7 where the widened one reads 6.7e-12, so
  when a tie-prone score appears in one configuration, check every configuration that scores it.
- `MLXArray` is a CLASS, and its subscript setter writes THROUGH rather than rebinding. `var copy =
  original; copy[range] = rows` does not copy: both names refer to one object, `_updateInternal`
  replaces its context in place, and the original is modified. A function that scatters into a
  parameter and returns it therefore mutates its caller's array while reading as pure. Swift cannot
  warn about the aliasing — from the language's side nothing is mutated at all, so the only trace is
  a "variable was never mutated; consider changing to `let`" note on a binding that plainly is being
  written to. Treat that note as the signal it is. Found in DeepSeek V4.1's image merge, which
  overwrote the text embedding it was handed. Slice (`original[0...]`) to get a separate array to
  scatter into, and assert in a test that the input is unchanged.
- A quantization block size is the RELEASE's to state, not the format's. DeepSeek V4 blocks its fp8
  weights at 128 and V4.1 at 32, each saying so in `quantization_config.weight_block_size`, and the
  reference reads it. A dequantizer holding the constant decodes a V4.1 weight against a quarter of
  its scale grid and produces wrong values with no error. The structural check could not catch it
  either: it asserts the scale shapes the release HAS, never the shape the block size IMPLIES, so
  two halves of the port held different answers and nothing compared them. Where a decode depends on
  a number a config states, test that the stated number reproduces the stored shapes.
- Swift's String is the wrong key for anything a reference keys by code points, and three separate
  behaviours say so. `==` and `hashValue` compare under CANONICAL EQUIVALENCE, so two combining
  marks in either order are one key to a `[String: Int]` and two to a Python dict. `String.contains`
  matches GRAPHEME CLUSTERS, so searching for a bare U+FFFD does not find one that a combining mark
  has joined into a cluster. `String(data:encoding:.utf8)` STRIPS a leading byte-order mark, where
  `String(decoding:as: UTF8.self)` keeps it and substitutes U+FFFD for an invalid sequence, which is
  what a Python `decode(errors="replace")` does. All three appeared in one function while porting
  DeepSeek V4.1's token collapse, each costing a rebuild to find. Key such a dictionary by
  `Data(key.utf8)`, search `unicodeScalars`, and decode with the stdlib.
- Timing a test suite by reasoning about the slow test is how to be wrong five times. A DeepSeek
  test that reads 0.054 s ALONE read 67 s inside its suite, and the cost belonged to a different
  test entirely — one that ran earlier, allocated heavily, and left the process in a state the
  GPU-touching tests afterwards paid for. A per-token regex, an autorelease pool and three redundant
  JSON parses were each blamed and each fixed with no measurable change. `swift test --filter <class>
  --skip <test>` answers in one run what none of those guesses did: run the suite without the
  suspect and compare. Do that before changing code, and never write a benchmark into a comment
  that was not run.
- A reference can DEQUANTIZE ON LOOKUP rather than at load, and a port that dequantizes at load has
  to fold the scale in itself. DeepSeek V4.1's n-gram table stays fp8 in memory and
  `ParallelEngramEmbedding.forward` multiplies each fetched row by its per-row block scale as it
  gathers it, so the table's `weight` alone is not the table. Applying the raw weight to a float
  module read cosine 0.96 — wrong, but close enough to read as a precision problem rather than a
  missing factor, and the layers after it inherited the error. When a reference's `forward` touches a
  parameter's companion scale, the port's LOADER owes that multiplication.
- A GATED Hugging Face repository still serves its `README.md`. That file renders the gate page (the
  `extra_gated_prompt` front matter lives in it), so a range request on it returns 206 for any
  authenticated caller while `config.json` and every weight return 403. A 206 on the README is
  therefore no evidence of access, and one earlier note in this repository claimed access on exactly
  that basis and was wrong. Probe a real file, and read `gated` from the model DETAIL endpoint rather
  than the list endpoint, which reports `null` for every repository whether gated or not. Accepting a
  license is a user action; an agent does not click through one. When a release is gated, look for an
  ungated sibling of the same architecture before writing the structural check off — FLUX.2 [klein] 4B
  and the diffusers organization's LTX-2.3 conversion each rescued one — and where none exists, a
  release's published parameter total can still pin a declared configuration exactly, as it does for
  FLUX.2 [dev].
- A test process that loads many models back to back must clear MLX's cache between them. The
  GPU cache survives from test to test, and the accumulation starves the largest float32 forward
  (Gemma E2B, ~20 GB) into a Metal command-buffer timeout — a process kill that truncates the run
  with "0 failures" reported. Measured: the same test passes in 25 s alone and dies mid-suite.
  `NFKMLXReferenceParityTests` clears in `tearDown` (`NFKMLXGPU.clearCache()`).
- MLX's `/` on integer arrays is TRUE division: it promotes to float rather than truncating, where
  the PyTorch or Python line it is ported from divided integers. It raises nothing, and the result is
  usually still a number the next operation accepts, so the failure surfaces far away — in Qwen4-Exp
  it made `(position + 1) / ratio` a half-integer block count, which let a query attend to the block
  it sits halfway through and cost only the layers that read the index. Use `.floorDivide(_:)` where
  the source means `//`.
- Never assign to a `@ParameterInfo` or `@ModuleInfo` property. `attention.sink = newValue` aborts
  the process with "please call update() on the array rather than setting it" — not a thrown error, a
  fatal one, which in a test run kills the process and silently truncates the reported test count (a
  suite of 10 reported 6 and still said "0 failures"). Mutate through
  `update(parameters: ModuleParameters.unflattened([...]))` instead. Same family as the numeric-key
  trap below.
- Never hand `ModuleParameters.unflattened` two entries with the same key. It recurses to a
  stack overflow — a SIGSEGV process kill, not an error. A Python dict deduplicates the same
  collision silently, so a remap ported from a converter carries the hazard invisibly; a rename that
  deliberately collides two aliases of one shared tensor (RAFT's `norm3`/`downsample.1`) must build
  into a `[String: MLXArray]` first.
- Never give a `@ModuleInfo` a numeric key (`@ModuleInfo(key: "0")` to mirror a reference
  `nn.Sequential` position). MLX's `update(parameters:)` parses a numeric key as an **array index**, so
  the unflattened checkpoint arrives as a list where the module tree has a child module, and the update
  aborts the process (`try!` over `UpdateError.incompatibleItems` inside MLXNN). Use semantic keys
  (`conv`, `bn`) and translate the reference's positions in the model's `remapReferenceKey` — RVM's
  covers every form. A genuine `[Module]` array property is fine; that is what numeric keys are for.
- Padding modes: MLX offers `.constant` and `.edge` only. Reflection padding is
  `NFKMLXResample.reflectPadded` — a border approximation is not cosmetic in a network that normalizes
  over whole feature maps (it cost style transfer a 0.049 mean pixel error).
- Download-and-build coverage (`NFKMLXDownloadTests`): the hub/factory happy path is tested hermetically
  with no network — a real safetensors is written to the exact cache location the hub resolves, so
  `NFKHFHub` cache-hits and the sync + async factories build from it (proving the download → registry →
  factory → `loadWeights` chain and byte-exact weight flow). A separate **live download** test through
  `NFKMLXHub` is gated behind `INFERKIT_LIVE_MODEL` / `_REPO` / `_WEIGHTS_PATH` (optional `_REVISION`) and
  skips unless they are set, so CI stays green while the real Hugging Face path stays runnable on demand.
  Per-model correctness against real trained weights (the validation sweep) still needs a converted
  checkpoint fed to that live test.

- **`freeze()` does not stop a `BatchNorm` from training.** `train(_:)` sets the flag on every module
  in the tree and freezing marks parameters as taking no gradient; the two are independent, and
  `BatchNorm` branches on the flag alone. A frozen backbone under a head-only fine-tune therefore
  normalizes with the training batch's statistics instead of the released ones, and folds the batch
  into `running_mean` / `running_var`, which a checkpoint write persists. `NFKMLXTrainer` returns every
  module that keeps running statistics and has no trainable parameter to evaluation mode after
  `train(true)`; every other module trains, so a dropout in a frozen encoder still drops, as PyTorch's
  `model.train()` runs it. Consumer-facing write-up and probes: `Docs/mlx-runtime-hazards.md`.

- **`update(modules:)` rebuilds a container from the entries an update names.** For an array it
  branches on the first named entry. A module there replaces the whole array with the entries named,
  so an update naming a prefix drops the rest of the array with no error. An empty first entry (a path
  through `layers.1` alone) is refused. A sub-tree there recurses block by block and throws on a gap.
  A module dictionary is rebuilt from the keys named, so naming one key drops the others. Probe:
  `testUpdatingAnArrayThroughAPartialPathTruncatesOrRefuses`.
  - **Where it struck.** The gradient-safe convolution swap was refused on W2V-BERT's 24-layer stack
    (layers 1 to 23; layer 0 swapped). `NFKMLXLoRA` sent one batch from the root, then fell back to
    each replacement's owner on a throw. That left two holes: adapting the `Linear`s of a
    `[Linear, GELU, Linear, Dropout]` array dropped the `Dropout` silently, because the batch did not
    throw, and a `Linear` held directly in an array was refused when the batch did throw. No shipped
    recipe selected such a layer. MLXNN's own `quantize(model:)` sends the same root batch through the
    non-throwing `update(modules:)`, which is a `try!`. `NFKMLXQuantization.quantize` skips a `Linear`
    whose input width the group size does not divide, so a skipped last entry of an array dropped the
    tail and a skipped first entry aborted the process. The shipped quantized models escaped because
    their `Linear` arrays (Music 3's `audio_heads`, `to_out`) share one input width, so an array was
    packed whole or skipped whole.
  - **The rule.** Replace a child through its owner: `NFKMLXModuleReplacement.place`, which LoRA, the
    convolution swap, and the quantizer use. A child held directly in an array or a dictionary goes
    back with its owner's whole container, every other entry unchanged. MLXNN's `quantize(model:)`
    and `QuantizedLinear.quantize(model:)` are the two MLXNN entry points that batch module
    replacements from the root; quantize through `NFKMLXQuantization`. A root call whose filter
    names only direct children of the root (an embedding-only pass on `embed_tokens`) is safe.
  - **`update(parameters:)` is not affected.** It walks each named array beside the module's own
    array and writes values in place; an entry the update does not name stays as it is.
  - **The limit.** A module held directly in an array nested inside another array (`[[Module]]`)
    cannot be replaced: the array branch throws `unexpectedStructure` when the first named entry is
    itself an array, and no owner module sits between. `place` throws for it. A module one level
    further down (a block inside `[[Block]]`) has the block as its owner and is placed normally.

- **A parent's `unfreeze()` reaches a `BatchNorm`'s running statistics.** `BatchNorm` re-freezes
  `running_mean` / `running_var` in its own `unfreeze` override, but a recursive `unfreeze()` on a
  parent walks the tree with the parent's visitor and never calls that override, so the statistics
  come back into the trainable set. Their gradient is zero; a decoupled weight decay still shrinks them
  every step. `NFKMLXTrainer` freezes them again before every run. A module that must keep a parameter
  out of training however its tree is unfrozen overrides `noGrad()`, which is what the trainable filter
  reads. Probe: `testAParentsUnfreezeMakesABatchNormsStatisticsTrainable`.
  - **Quantized layers thaw the same way.** `QuantizedLinear`, `QuantizedEmbedding`, and the package's
    `NFKLMQuantizedSwitchLinear` freeze every array they hold when built. A parent's `unfreeze()` makes
    the packed `uint32` weight, scales, and biases trainable, and `QuantizedEmbedding` has no `unfreeze`
    override, so it thaws under its own call too. The next gradient aborts the process:
    `[QuantizedMatmul::vjp] no gradient wrt the quantized weights`. `NFKMLXTrainer.freezeHeldState`
    freezes every `Quantized` module's arrays with the statistics; `NFKLMQuantizedSwitchLinear`
    re-freezes in its own `unfreeze` as `QuantizedLinear` does. Probe:
    `testAParentsUnfreezeThawsAQuantizedLayer`.
  - **Audit, 2026-09-30.** Every `unfreeze` caller in the package is a recipe that runs through
    `NFKMLXTrainer`, except `NFKMLXLoRA.merge`, which now applies the same freezing after it unfreezes.

- **MLXNN's `BatchNorm` folds the biased batch variance into its running variance.** PyTorch's
  `BatchNorm` and TensorFlow's fused kernel fold the unbiased one. The difference is `n / (n − 1)` for
  `n` values per channel, which is below one part in ten thousand over any feature map the shipped
  recipes normalize and a factor of two over two values. A port that trains through a normalization
  over a handful of values per channel needs its own. `NFKTorchBatchNorm` follows PyTorch, and every
  normalization a recipe trains against a PyTorch reference builds it; Basic Pitch's
  `NFKBasicPitchBatchNorm` follows TensorFlow. Probe:
  `testABatchNormFoldsTheBiasedVarianceIntoItsRunningVariance`.

- **`update(parameters:)` writes into the arrays a module already holds.** It calls `_updateInternal`
  on each existing array, so a dictionary of `parameters()` taken before a training run holds the same
  objects the run updates, and reads the values after it. A test comparing "before" with "after"
  through such a dictionary sees no change for any parameter, trained or not, and a check that a frozen
  parameter stayed put passes whatever happened. Snapshot evaluated copies (`$0 + 0`, then `eval`).
  A cosine helper that returns 1 for a zero-length difference hides the same mistake, so return 1 only
  when both sides are zero. Both struck Basic Pitch's recipe tests on 2026-09-25.
  - **What stays safe.** The update repoints the target's own objects and never hands out the value's,
    so updating from another module's live `parameters()` (a head re-initialization, the convolution
    swap's copies, a weight average applied to the network) shares no object. An operation such as
    `now - start` captures the value its inputs hold when it is built, so a lazy difference taken in an
    observer records that step.
  - **One object at two paths.** `valueAndGrad(model:)` writes every path's tracer into the shared
    object, and the last path in `items()` order wins, so that path carries the whole gradient and the
    other gets zero. The optimizer's update walks the same order, so the last write is the one with the
    gradient, and the tie trains correctly. A per-path replacement (the convolution swap, LoRA) gives
    each path its own module and unties it for the run. The package ties weights through one path (a
    single `shared` embedding, remapped at load) and holds no module at two paths.
  - **A recomputed block puts back second handles (2026-11-21).** A custom function whose backward reruns a
    block places its primals in the block with `update(parameters:)` and then puts the held arrays back.
    Holding `block.trainableParameters()` for the put-back holds the same objects, which the placement has
    already overwritten, so the put-back writes the primals over themselves and the block leaves the backward
    holding the inner function's arrays. `NFKMLXCustomFunction.recomputed(_:_:)` keeps a second handle on
    each held array (`mlx_array_set`) and puts those back. Every recomputed block in the package (TRELLIS's
    flows, Wan, Wan Animate, LTX-2) runs through it.
  - **Audit, 2026-09-30.** Every source `update(parameters:)` caller and every test snapshot that
    outlives an update was read; the snapshots copy (`+ 0`, `* 1`, `asArray`) or compare separate
    modules, and none aliased.

- **A module starts in training mode.** mlx-swift's `Module.training` is `true` until something calls
  `train(false)`. A network with no `Dropout`, `BatchNorm`, or stochastic depth never notices, which is
  how an inference port can ship without ever setting the flag. The day a recipe adds those layers,
  inference starts running them: All-In-One's released parity fell to an embedding cosine of 0.867
  when its training dropouts arrived, with the loader blamed first. A network that holds a
  training-only layer calls `train(false)` in its own initializer, and `NFKMLXTrainer` switches it on
  for a run and restores the prior flag.
  - **A test that sets the mode itself hides a backend that does not.** SegFormer's and LaMa's parity
    tests called `net.train(false)` before measuring, and their backends never did, so the shipped
    backends normalized each image by its own statistics while the parity numbers held. Both networks
    now switch in their initializers (`testANetworkIsBuiltInEvaluationModeAndKeepsItsStatistics`).
  - **Audit, 2026-09-30.** The mode-dependent layers are `BatchNorm` (and the package's subclasses),
    `Dropout` with a nonzero rate (All-In-One, VAD), and the branches in All-In-One and RT-DETR. LoRA
    adapters hold none, and the convolution swap carries each original's mode. Every network holding a
    mode-dependent layer switches in its initializer; BiSeNet and BiSeNetV2, MODNet, RF-DETR and its
    segmentation network, RVM, BiRefNet's encoder and decoder, U²-Net, IS-Net, Parakeet, Canary,
    Granite Speech, and S3Gen moved there from their backends and loaders, which keep their switches
    for modules a load adds. A test that needs a non-degenerate output from random weights compares an
    unclamped quantity: RVM's recurrence test reads the foreground with the alpha.

- **A quantization group size other than 32, 64, or 128 kills the process (2026-10-28).** MLX's
  `quantize` aborts with "The requested group size 16 is not supported" through its fatal error handler;
  nothing throws. `NFKMLXQuantization.quantize` passes the group size through, so a factory that takes
  `NFKModelLoadOptionQuantizationGroupSize` validates it first and throws
  `NFKMLXError.unsupportedConfiguration`, as `NFKMLXTripoSR.network` does. The same bound applies to a tiny
  test configuration: a backbone a group size does not divide is skipped, one narrower than 32 cannot pack at all.
- **An audio front end ends the process on a clip with no frames.** A backend checks the resampled clip with
  `NFKMLXAudioRate.require(_:atLeast:sampleRate:)` before the front end runs, and refuses a shorter one
  with the shortest length it takes.
- **A run that waits on a detached task stays off Swift's cooperative pool.** `NFKMLXVideoFile.blocking`
  parks its thread until a detached task finishes. Enough such runs on the cooperative pool leave no
  thread for the tasks they wait on, and the process hangs. `NFKMLXGenerationBackend` runs on its own
  serial queue for this reason.
- **A tensor addressed to an absent optional module kills the process.** `Module.update(parameters:)`
  ignores a key the module does not declare, but a key under an optional `@ModuleInfo` that is nil
  reaches the item `.none`, whose case falls to `default` and throws `incompatibleItems`; the
  non-throwing `update(parameters:)` runs it under `try!`. `NFKMLXWeights.apply` finds such a key before
  it touches the module and throws `weightsMismatch` naming it, whatever `strict` is; a direct
  `update(parameters:)` still traps. `ModuleParameters.unflattened` itself traps on sibling keys that mix
  integer and named components. RT-DETR met it when its fine-tune
  network gained `denoising_class_embed`, nil at inference: every release carries that tensor, so every
  released load would have trapped. A loader for a module with an optional child drops that child's
  tensors while it is nil.

- **A gather cannot be differentiated through its indices.** `takeAlong` or `take` whose index array
  was computed from parameters ends the process when a gradient is taken: `[gather_axis] Cannot
  calculate VJP with respect to indices`. The index has no gradient in any case, since `floor`, a
  comparison, or a sort order is piecewise constant, but MLX does not infer that. An inference port
  never meets it; the first fine-tune does. RT-DETR's deformable sampling (cells from `floor` of the
  learned offsets) and its top-k query selection (`argSort` of the class scores) each pass their
  indices through `stopGradient`.

- **A GPU scatter-add sums colliding updates in an order that changes from run to run (2026-11-21).** The
  gradient of `take` is a scatter-add, and where several gathered rows read one source row (a sparse
  convolution's neighbor table, a voxel grid's parents) their contributions add in whatever order the GPU
  threads reach them. Two plain backwards of a tiny TRELLIS latent flow under `.all` then differ: on voxels two
  apart, whose parents at half resolution are neighbors, 20 of 84 gradient arrays differed by up to 4.47e-08
  (the input blocks' convolutions, upstream of the half-resolution grid's scatter); on voxels one apart all 84
  differed. On voxels four apart, with no occupied neighbor at either resolution, 0 of 84 differed between two
  plain backwards, two recomputed ones, and the two kinds. A test that holds two backwards bit-equal places
  its sparse inputs so no scatter collides (`testRecomputingTheLatentFlowsBlocksKeepsItsLossAndGradients`).
  An optical-flow warp and an interpolating resize collide the same way: 306 of 316 BasicVSR gradients
  differ in every repeated step, by up to 3.3e-5 of a tensor's norm on seven 64-pixel frames. The scatter runs
  on its gather's stream, so with those `take` calls given `stream: .cpu` all 18 repeats equal the first step
  bit for bit, the convolutions still on the GPU (2026-12-26).
- **A seed fixes the weights; it does not fix the gradients.** `NFKMLXRandom.seed` makes a net's
  initialization exactly reproducible, and a test that reads a training loss looks deterministic
  because of it. It is not. Measured 2026-09-19 on an M1 Max (macOS 26.6.2, Xcode 27), seeding
  `20_260_904` and building `NFKMLXRVMNet(.tiny)`: the parameter sum is bit-identical across runs,
  while six SGD steps from those identical weights land somewhere different on every run. Over 12
  seeded GPU runs the final loss ranged 0.13 to 0.54 against that
  first loss of 0.52, and the run ended higher than it started **5 times out of 12**. The same test
  passed three times out of three in isolation, which is what made it read as order-dependent when
  it is simply a coin flip.
  - Most of the nondeterminism enters at the backward pass. The loss recorded at step 0, taken before
    that step's update, read `0.5203694` on all 24 CPU runs and on 11 of the 12 GPU runs, and step 1
    onward moves every time. **Superseded in part:** the reading of three identical training-mode
    forwards was three samples. At 180 builds the CPU forward takes four distinct values between
    0.51985323 and 0.52548116, so the forward is not exact either. See "The buffer cache corrupts a
    backward pass" below.
  - It is not GPU-only. The CPU device is not bitwise reproducible either, but the same six steps
    there land between 0.171 and 0.208 over 24 runs against the same first loss, so the margin is
    roughly eight times the spread. On the GPU the six-step margin is smaller than the spread, and
    lengthening the run does not buy enough: at 12, 20, and 30 steps the worst final loss was 0.502,
    0.472, and 0.438, all inside the band the six-step runs already covered.
  - **Superseded:** that test was pinned to the CPU with `NFKMLXDevice.perform(on: .cpu)`, and is not
    any more. A CPU training run kills its process about one time in ten, and the GPU is both correct
    and crash-free under the trainer's default cache policy. See "Training-mode work on the CPU kills
    the process" below.
  - The other loss-descent assertions in the package have margins that clear this noise by an order
    of magnitude and are left alone: `NFKMLXTrainerTests` asks for a tenfold fall over 100 steps, and
    `NFKMLXZeroDCETrainingTests` measured 2.57 → 0.13 over 60 steps with a spread under 0.01.
    `NFKMLXTrainingDeterminismTests` pins both halves of the finding.
  - The rule this leaves: a single-digit-step training run is noise on this runtime. Assert on
    something the noise cannot reach, such as parameters moving or a long run's fall on a pinned
    device. Never assert on the shape of a short loss curve.
- **A seed fixes the weights only when the draws run in a fixed order (2026-11-18).** mlx-swift's
  `NestedItem.mapValues` maps a dictionary through Swift's `Dictionary.mapValues`, whose order follows
  the per-process hash seed, so `module.trainableParameters().mapValues { MLXRandom.uniform(…) }` hands
  each draw of a seeded stream to a different parameter in every process. `flattened()` sorts the keys
  and is stable. The shared test helper `NFKMLXSpeechEnhancerLiveStreamTests.randomize` drew through
  `mapValues`: `NFKMLXNemotronASRTests` decoded 250, 240, or 230 tokens from the same seed across
  processes, its stream-to-clip gap and floor moved with the network, and CC#123 went red on one draw.
  The helper now draws over `flattened()` and writes back through `ModuleParameters.unflattened`.
  Within one process the GPU forward is bitwise repeatable; the run-to-run spread was the network.
- **A draw without a key is seeded from the clock (2026-11-22).** mlx-swift's `MLXRandom.globalState`
  starts from `DispatchTime.now().uptimeNanoseconds`, so an `MLXRandom` call with no `key:` differs in every
  process that has not seeded it. `NFKMLXLoRALinear` and `NFKMLXQuantizedLoRALinear` draw `lora_a` that way.
  `lora_b` starts at zero, so a recipe's first loss cannot see `lora_a` and repeats to the bit; every later
  step moves. Measured on c515aca8, two processes each:
  - LTX-2.5 22B 4-bit QLoRA (`testLTX25QLoRAStepOnReleasedWeights`): step 1 3.8457108 both times, step 2
    4.04394 and 4.0451827 (spread 1.2e-3), step 3 4.4233313 and 4.4229584.
  - Wan 2.1 1.3B LoRA (`testA13BLoRAStepOnReleasedWeights`): steps 1 and 2 equal to the bit, step 3
    0.09864772 and 0.09864781.
  The two-block released-geometry tests held every step exact because they call `MLXRandom.seed` before each
  run. `NFKMLXFineTune.run(seed:)` runs the freezing and the loop under a `RandomState` seeded with the
  recipe's seed, and every recipe that takes a `seed` passes it. With it (seedfix-r1, 2026-11-22), two processes
  of each test repeat every step to the bit: LTX-2.5 [3.8457108, 4.0450883, 4.425347], Wan [0.061486945,
  0.055976998, 0.09864772]. No GPU nondeterminism remains in these steps.
- **A backward overflows the stack over an input drawn after many unevaluated draws (2026-11-23).** Each draw
  without a key splits MLX's global `RandomState` lazily and keeps the new half, so the chain of splits grows
  until a draw that shares it is evaluated. An array drawn from that state carries the whole chain, and mlx's
  `vjp` walks every input of the traced graph recursively, so a backward over that array overflows the main
  thread's stack (SIGSEGV, `KERN_PROTECTION_FAILURE` in the stack guard). Probe on one `Linear`:
  - 2,000 unevaluated draws, then a lazily drawn input: passes.
  - 40,000 unevaluated draws, then a lazily drawn input: SIGSEGV.
  - 40,000, with the input evaluated before the trace: passes.
  - 40,000, with only the layer's parameters drawn lazily after them: passes.
  `NFKMLXTrellisTests` run as a whole class crashed in `testTheRecipesRecomputeTheBlocksForTheirRunAndRestoreTheFlowsSetting`
  at a recursion depth of 13,549 to 13,553 from 8b90d6e9 on, with or without the recipe seed. The 35 tests before it
  leave random initializations unevaluated where loaded weights replace them, and that test draws its example
  without a key. Evaluating each step's arrays before the trace in `NFKMLXFineTune.run` (11653a83) took the class
  to 40 of 40 (494.5 s, peak 12.3 GB). The evaluation now sits in `NFKMLXTrainer`'s shared loop, so every entry
  point does it, a direct `NFKMLXTrainer.train` caller included (`testAStepOverAnInputDrawnAfterManyUnevaluatedDrawsTrains`).

- **What core 0.32.5 changes against 0.32.2 (read in the source, 2026-12-26).** mlx-swift 0.33.1 vendors core
  0.32.5, and so does the commit the package pins; it pinned core 0.32.2 before. None of the effects below is
  measured unless it says so.
  - **`addmm` rounds once at half precision on every path** (#4769). The matrix-vector kernels add the bias in the
    accumulation type. `NFKLinear` and the one-row kernel exist because core 0.32.2 rounded twice on one row.
  - **Attention.** The backward of fused attention has its own kernels (#4563), with scores kept in float32 at half
    precision (#4910); core 0.32.2 differentiated the unfused form. No gradient in the package takes them: see the
    entry below. New fused paths cover head dimension 512,
    causal head dimension 256, and few query rows (#4487, #4518, #4893, #4723). A boolean mask is converted before
    it is broadcast.
  - **Convolution.** The loader for kernels above 16 taps checked bounds the wrong way round when flipped, which is
    the backward (#4750). Kernel positions held in 16 bits are 32 (#4672). Reads past a partial output tile are
    gone (#4653). Grouped convolutions with 8 channels per group take another kernel (#4617), and so do depthwise
    ones with a multiple of 8 channels. An input gradient under uneven padding has the right shape (#4662).
  - **Quantized products.** 3 to 16 rows take a new matrix kernel (#4712, #4787, #4860), and split-K partial sums
    stay in float32 (#4641). `NFKMLXRowsQuantizedKernel` exists for 2 to 8 rows on core 0.32.2.
  - **Matrix products.** The gradient of `matmul` and `addmm` multiplies in transposed order when an operand is
    transposed, so its summation order moves. A long product with few outputs takes other tiles (#4850). `gatherMM`
    has new kernels (#4567).
  - **Element-wise.** `sigmoid` uses the precise exponential (#4461), `expm1` reduces its argument more accurately
    (#4780), and a constant inside a compiled kernel keeps every digit (#4511).
  - **CPU.** Reductions of half types accumulate in float32 (#4387), `exp`, `sin`, `cos`, and `erf` keep float64
    (#4789), and quantized products accumulate more precisely (#4803).
  - **Random numbers.** The unseeded default key differs from thread to thread (#4857). A seeded draw's bits come
    from the same generator.
  - **Memory and streams.** A buffer the caller owns is no longer wired (#4883). A checkpointed function's gradients
    wait for one another (#4907). `depends` places its zeros on the operation's own stream.
  - **A second GPU queue, on core 0.32.2 only (read in the source).** mlx-swift runs on a stream of its own, so a core
    operation that names no stream lands on the thread's default one, a second queue. #4746 in core 0.32.5 names the
    stream in each place below.
    - A gradient copied every evaluated parameter there, and `depends` made its zeros there. A parameter now shares its
      buffer, with no copy.
    - `gather` and `scatter` broadcast their indices there when two or more differ in shape. mlx-swift passes the
      `0...` of `x[0..., rows]` as an index of its own, so that subscript does it. `resizeBilinear` is built from such
      subscripts, and image inference through it used both queues. `take(_:axis:)` passes one index and does not.
    - The first queue then waits for the second, and the second for the first. Core 0.32.3 also changed what a fence
      waits for, the count of the array it needs in place of the latest count (#4552).
    - **The timeout it goes with (measured 2026-12-26).** `testASeedMirrorsAndCutsThePictureWithItsMatte` builds a
      picture through `resizeBilinear`, with no gradient. Alone in a process, with the pins alternating, it ended with
      "Caused GPU Timeout Error" in 5 of 55 runs on core 0.32.2 and in 0 of 55 on the pinned commit. At equal rates all
      five fall on the old pin about 1 time in 32. On the old pin a recorder showed the second queue holding only
      index broadcasts, and the gathers waiting for them.
    - The runs do not separate #4746 from #4552. No timeout is recorded on `main` itself, and the Wan training
      timeouts are not measured on this commit.
  - **mlx-swift.** `compile` keeps one cache per calling thread, so a compiled function is traced again on each
    thread that calls it. The compiled Qwen3.5 decode step is such a function. `compile(inputs:)` no longer returns a
    `@Sendable` function, and a custom function's closures must be `@Sendable`.
    `eval` holds its lock only while it encodes and waits outside it. A bfloat16 scalar is built from
    its bits, without an `astype`. `Linear.weight` and `bias` are variables. `crossEntropy` and `nllLoss` are right
    for a class axis other than the last, and `tripletLoss` takes the p-th root.
  - **Workarounds this may retire.** Each stays until a measurement on core 0.32.5 says otherwise:
    - `NFKMLXGradientSafeConvolution` and Wav2Vec2's sliced convolution (#4750).
      `NFKMLXGradientSafeConvolutionTests` prints MLX's own gradient beside the sliced one.
    - `NFKDemucsConvT1d`'s 1-D operator in training (#4672). Its fault began at 8,192 positions at stride 4, which
      is position 32,768, one past what 16 bits hold.
    - `NFKLinear`'s doubled row and the one-row kernel (#4769).
    - `NFKMLXRowsQuantizedKernel` (#4712, #4787, #4860).
    - `NFKMLXTrainingCachePolicy/disabledOnGPU`, under the exit condition below.
    - `upscaleSequence`'s evaluation of each flow pair, if the padding fault caused that failure (#4660).
  - **Figures that moved (0.33.1 against core 0.32.2, bf16 parity class, 2026-12-26).** 425 of 461 printed lines are
    identical. The float32 cosines that moved stay at 0.99999999999 or better; Qwen3 32B cut4 moved most, 0.9999999999960
    to 0.9999999999919. The bf16 summaries that moved: nemotron-3-nano-4b 3.155e-5 to 4.692e-5, pplx-decider-flash 3.58e-6
    to 9.31e-6, nemotron-nano-9b 9.53e-5 to 1.06e-4, granite-h1b 4.82e-5 to 4.94e-5, nemotron-asr 2.63e-4 to 1.82e-4,
    qwen3.5-4b 2.97e-5 to 2.16e-5, qwen4-exp-cut2 6.91e-5 to 5.51e-5. MLX's own 128-tap convolution gradient went from
    cosine 0.880444 to 0.9999999999987 (#4750).
    These come from the bf16 parity class alone. `Docs/model-parity.md`'s half-precision table states
    the figures of the pinned commit, `5062160`, two commits after 0.33.1. The summaries above read the same on it.
  - **nemotron-3-nano-4b's shift accumulates over the layers.** Run alone on the reference's input, 38 of its 42 layers
    print the same figures on both versions, and the other four (0, 7, 11, and 16) move by at most 2.5 %. End to end,
    the distance from float32 separates gradually, 1.17e-5 to 1.31e-5 after layer 31 and 1.06e-4 to 2.09e-4 after layer 41.
    The logits pass the reference's own distance (4.168e-5) and come closer to the bf16 reference, 5.57e-5 to 4.10e-5.
    The test holds the last state and the logits to twice the reference's own distance. The last state now sits at 1.84
    times it, where it sat at 0.93, and the logits at 1.13.
  - **The whole check against the last one on core 0.32.2 (2026-12-27).** The new side ran on `5062160`. Of 12,798
    printed lines matched one to one, 2,676 moved, 2,313 of them cosines. Where a cosine's distance from 1 more than
    doubled, that distance is at most 5e-7. The earlier check ran on an older main, so part of the movement can come
    from commits in between. The other tables of `Docs/model-parity.md` keep the figures of their own runs.
    pplx-decider-flash's largest probability gap at bf16 went from 0.0040 to 0.0121, inside the 0.013 its row states,
    and its six decisions are the same.

- **A gradient never takes MLX's fused attention (2026-12-26).** From core 0.32.4 MLX differentiates
  `scaledDotProductAttention` with kernels of its own. Core 0.32.5's have four faults:
  - **8 or fewer query rows end the process.** "the vector kernels do not produce a logsumexp", with no array mask
    and a shape the vector kernels take. Florence-2's LoRA recipe reached it. ml-explore/mlx#5188 fixes it.
  - **A view gets another array's gradient, with no error.** The backward applies a contiguous input's buffer offset
    twice. For batch 1 of 4 the output is right to 1.7e-7, and the query, key, and value gradients are 1.77, 1.75,
    and 1.52 away, relative. #5223 fixes it. An input the backward copies first, which a transposed one is, has no offset.
  - **float16 loses accuracy where the cotangent is small** (#5012, in core 0.33.0; not measured here).
  - **Peaked attention loses accuracy.** The kernel forms the weights as `exp(score − logsumexp)` and takes the row
    term from the forward's output. In Wav2Vec2's last layer, whose largest weights average 0.75, the query gradient is
    6.65e-4 from float64 against 9.4e-5 for the separate operations. Separate operations in the kernel's formula give 6.66e-4,
    and with one softmax for both 9.4e-5. The recipe's gradient cosine fell from 0.99999993 to 0.99987. No upstream fix is known.
  - **What the package does.** Every model attends through `NFKMLXAttention.scaledDotProductAttention`. It asks MLX
    whether the thread has an open gradient trace (`NFKMLXIsTracingGradient`) and then runs the separate operations
    core 0.32.2 ran there; inference keeps MLX's kernel. An app's own loop over a package model is covered too.
    `NFKMLXAttentionTests` holds the first two cases to float64 and fails on a direct call in the sources.
    With it, Florence-2's recipe finishes. After one optimizer step, Wav2Vec2's loss is 9.8e-5 from the float64
    replay's, relative. It was 5.0e-3 on the fused backward, and the bar is 6.4e-4.
  - **A custom function around the fused forward is no cure.** Its forward runs inside the trace, where MLX still asks
    the vector kernels for the logsumexp. `MLX_SDPA_VJP_FALLBACK=1` restores MLX's unfused backward for a whole process.
  - **The query reads mlx's C++.** mlx-c does not report the trace. `NFKMLXGradientTracing.cpp` declares
    `mlx::core::detail::InTracing::trace_stack` itself, so check it at every pin change.
- **mlx's debug checks ran in release builds of mlx-swift 0.33.1 (2026-12-26).** From core 0.32.5 every evaluation
  verifies its buffers unless `NDEBUG` is defined, and 0.33.1 defines it nowhere. Seven release timings, FLUX's decoder
  to Whisper large-v3's decode step, stayed within 7 % of core 0.32.2. A Qwen3 0.6B decoder at 4 bits fell from
  94.2 to 60.7 tokens a second, and returned to 91.5 with `NDEBUG` (medians of four runs, M1 Max). mlx-swift#537
  defines it in release builds, and the pinned commit carries it. In a second session the decoder read 94.8 on core
  0.32.2, 91.7 on 0.33.1 with `NDEBUG`, and 90.6 on the pinned commit with `NFKMLXAttention`, four runs each.
  A debug build still runs the checks, under `swift build`, `swift test`, and Run in Xcode alike.
- **A debug build pays for mlx's check on every evaluation (2026-12-27).** Qwen3.8 27B at 4 bits with the published
  loop bridge, one pass, 160 tokens, debug, on an M1 Max: 1.60 and 1.60 tokens a second with the check, 4.08 and 3.97
  with `-Xcxx -DNDEBUG`, in the order with, without, without, with. Core 0.32.2 read 4.23 on another day.
  `NFKMLXDeepSeekTests` took 348 s with the check and 127 s without, one run each. The check runs once for
  every operation mlx encodes on the GPU. The commands are in `build-and-verification.md`
  ("Debug builds without mlx's check"). A package cannot define a macro for its dependency, so an app built in Debug
  runs the check. A speed figure comes from a release build.

- **A wrong backward pass on the GPU, fixed in mlx core 0.32.0 (2026-09-19, resolved 2026-09-20).**
  Measured on an M1 Max (macOS 26.6.2, Xcode 27, mlx-swift 0.31.6).
  - **The fault is in mlx core and the current release does not have it.** The graph was transcribed
    into Python `mlx.nn` and reproduces against `mlx` directly, so it sits below the Swift bindings.
    The Python CPU reference is 1.425528234774301e-07 against the Swift 1.42553e-07, which is how the
    transcription is known to be the same graph. GPU readings matching the CPU with the cache
    untouched: 0 of 25 on core 0.31.1, 2 of 25 on 0.31.2, 25 of 25 on 0.32.0, and 60 of 60 on 0.32.2.
    `clear_cache()` and `set_cache_limit(0)` each give 25 of 25 on 0.31.1, as they do in Swift.
    Python's `synchronize()` gives 25 of 25 where Swift measures 1 of 25, which is unexplained and
    does not change the conclusion.
  - **The fixing commit is not identified.** 146 commits separate 0.31.2 from 0.32.0. `Fix conv2
    gradients in grouped strided case on Metal (#3800)` matches by title and lands 2026-07-07, after
    the mlx-swift 0.31.6 tag of 2026-07-02. It is not confirmed: a lone grouped strided convolution
    returns the correct gradient on 0.31.1, at 8 of 8 for group counts 1 and 16 against strides 1 and
    2. The composed graph is still required, which agrees with the kernel survey below.
  - **Nothing is filed upstream for this.** The defect is fixed in the current release, so there is
    no report to make. The drafted report is withdrawn.
  - **Confirmed in Swift against mlx-swift `main` (2026-09-20).** Pinning the package to mlx-swift
    `main`, which vendors core 0.32.2, and running the watch alone in a fresh process reports the
    fault not observed at 20 of 20, against 0 of 20 on the 0.31.6 tag, the pin at the time, under the same
    command. The build takes no source change, and `NFKMLXBufferCacheGradientTests` passes on both
    runtimes. What is still unmeasured on 0.32.x is a training loop with the cache left on, which is
    the condition the trainer default answers to. Measure that before flipping it.
  - **The exit condition.** `InferKitMLX/Package.swift` pinned core 0.32.2 from 2026-09-24 and pins core 0.32.5
    from 2026-12-26. Run `swift test --filter NFKMLXUpstreamWatchTests` alone in a fresh
    process, measure a training loop with the cache left on, and make ``NFKMLXTrainingCachePolicy/unchanged`` the
    trainer default once both report the fault is not observed. The watch on core 0.32.5
    reports the fault not observed, 20 of 20; the training loop is not measured there. The bullets below record the defect as it behaves on core 0.31.1.
  - **The CPU is the accurate device, arbitrated rather than assumed.** On the smallest graph that
    shows the fault, central finite differences along the CPU gradient's own direction give ratios of
    0.968, 0.9996, and 1.000 at steps of 1e-2, 1e-3, and 1e-4. The norm is 1.42553e-07, returned on
    25 of 25 calls. Finite differences are built from forward passes alone, which is what makes them
    able to arbitrate between two devices that disagree about a gradient.
  - **The GPU is accurate on its first backward in a process.** It returns 1.42912e-07, confirmed at
    ratio 0.995. Of 25 calls in one process with the cache left alone, 1 matched; the other 24 took
    11 distinct values near 0.127 and 0.377.
  - **Two cache mitigations work and a synchronize does not.** Holding `cacheLimit` at zero gives 25
    of 25. Calling `clearCache()` immediately before each backward gives 25 of 25. A
    `Stream.gpu.synchronize()` before each backward gives 1 of 25, which is what doing nothing gives,
    so this is not a race at the backward boundary. An already-empty cache is also correct, which is
    why a reading taken after a training run can look healthy.
  - **What it is not, each measured.** It is not the gradient reading leftover values: filling the
    cache with buffers set to 0.0, 1.0, 1e3, and 1e6 leaves the wrong answer unchanged at about
    0.127309 in every case, and a gradient reading those bytes would move with them. Whether that
    fill reaches the buffers the backward reuses is not established, so this narrows the explanation
    without closing it. It is not random either: 0.127309 recurs run after run, which is a definite
    wrong value rather than garbage. An earlier draft of this entry asserted a recycled buffer that
    is not fully initialized; that is the hypothesis the fill was meant to confirm, and it did not.
  - **How much of the lazy graph is evaluated also decides it.** Materializing the parameters before
    calling `valueAndGrad` gives 12 of 12 correct. Evaluating the loss value together with the
    gradient, rather than the gradient alone, gives 12 of 12. Neither helps a training loop: over 20
    six-step runs with the cache on, the loss rose 2 times evaluating the value afterward and 5 times
    evaluating it alongside the model. The isolated probe and the training loop therefore do not
    respond to the same lever, and only the cache limit fixes the loop.
  - **Clearing per step is not enough inside a training loop,** because the step refills the cache
    before its own backward runs. Over 60 six-step GPU runs the loss ended above where it started 8
    times with the cache left alone, 4 times clearing per step, and 0 times with the limit at zero.
    Median final loss 0.496, 0.440, 0.322 against a first loss of 0.520. There is no way to clear
    between the forward and the backward: `valueAndGrad` runs both in one call, and MLX builds the
    graph lazily, so a clear inside the loss closure runs before anything executes.
  - **`NFKMLXTrainer` defaults to ``NFKMLXTrainingCachePolicy/disabledOnGPU``,** which holds the limit
    at zero for the run and restores it in a `defer`. The limit is process-wide, so a concurrent
    inference on another thread allocates without a cache until the run returns, and two concurrent
    trainers race on the restore. A CPU run is left alone deliberately; see the CPU crash entry below.
  - **Cost is throughput, and the cache is not holding the footprint down.** Over 10 steps of a
    40-layer 256-channel stack (23.6M parameters, 2776.2 MB active): 2.39 to 2.79 seconds with the
    cache, 3.02 without, so 15% to 26%. Peak active memory is 2776.2 MB either way, and the cache
    holds a further 4.58 GB. On the tiny matting net the setting is faster, 3.45 seconds against 4.82
    over 40 steps.
  - **It is specific to the graph.** Fourteen synthetic graphs are reproducible on both devices and
    agree to five or six digits, including smooth stacks to depth sixteen, global-pool gating,
    bilinear resampling, skip concatenation, and stacks of `relu`, `hardswish`, and `hardsigmoid`.
    Every single layer is exact. Within the matting net the disagreement appears at the **fourth**
    inverted residual: through the third the devices agree to three digits, at the fourth the CPU
    reads 1.43e-07 and the GPU 0.373.
  - **A seed fixes the weights and nothing after them.** The parameter sum is identical over 30 builds
    on both devices. The first forward's loss took four distinct values over 180 CPU builds, between
    0.51985323 and 0.52548116, because a `BatchNorm` over a batch of one divides by that batch's own
    standard deviation and turns a 1e-07 accumulation difference into a 5e-03 difference in the loss.
    A GPU forward is exact while no backward has run in the process.
  - **Unexplained.** The first six-step run in a fresh GPU process reported an anomalous first loss 19
    times in 20 with the limit at zero, 7 in 20 clearing per step, and 4 in 20 with the cache left
    alone. Later runs in the same process do not show it. Recorded rather than explained.
  - **How the first pass at this went wrong, because the trap is cheap to repeat.** An earlier reading
    concluded from six samples per condition that clearing per step was a complete fix, and that
    every forward pass was exact. Both fell over at 25 and 60 samples. A mitigation for a fault that
    appears in 24 of 25 calls looks total at n=6 whatever it actually does. Size the sample to the
    claim before writing the claim down.

- **Training-mode work on the CPU kills the process (2026-09-19).** A CPU training-mode forward ends
  the process at a rate near one run in ten. There is no exception to catch, and the suite prints
  "0 failures" for a run that died part way through, so read the exit code.
  - **Two stacks.** The CPU one faults on unmapped memory in MLX's convolution on MLX's own scheduler
    thread: `mlx::core::slow_conv_2D<float>` under `mlx::core::scheduler::StreamThread::thread_fn()`,
    as SIGSEGV `KERN_INVALID_ADDRESS` or SIGBUS `KERN_PROTECTION_FAILURE`. The GPU one throws from a
    completion handler where nothing can catch it: `mlx::core::gpu::check_error(MTL::CommandBuffer*)`
    on thread `com.Metal.CompletionQueueDispatch`, reported as
    `[METAL] Command buffer execution failed: Invalid Input`.
  - **Training mode is the trigger, not the backward.** Over 20 processes each: 60 evaluation-mode
    forwards crashed 0 times, 60 training-mode forwards with no backward crashed 2 times. Pooled over
    every run: a CPU training run crashed 5 in 62 with the cache untouched, 11 in 114 clearing per
    step, and 9 in 50 with the limit at zero. The same work on the GPU crashed 0 times in 122
    processes under every policy.
  - **Zero is the aggressive setting,** which is why the trainer leaves a CPU run's cache alone.
    Returning pages to the system is the operation the faulting stack implicates.
  - **Which models are exposed, and why.** `conv_2D_cpu` uses `explicit_gemm_conv_ND_cpu` only when
    every `wt_dilation` and `in_dilation` is 1 and the group count is 1, and calls
    `dispatch_slow_conv_2D` otherwise. A depthwise convolution has a group count equal to its channel
    count, so every MobileNetV3 inverted residual takes the faulting path on the CPU, as does any
    dilated convolution. Measured on the CPU, a depthwise convolution costs 6.98 times a dense one of
    the same shape.
  - **Evaluation mode is exposed inside a suite process.** On the core 0.32 pin, a full
    `InferKitMLXTests` run died with SIGSEGV in an evaluation-mode CPU forward of the tiny RVM net
    (`NFKMLXGradientDeterminismTests`, 2026-09-23), after the trainer's tests had emptied the cache;
    the same test passed three times alone. The 0-in-60 evaluation figure above is for a fresh
    process. That test now runs the composed forward on the GPU only, and a suite test does not run
    a composed depthwise or dilated net on the CPU.
  - **Both defects are watched, not asserted.** `NFKMLXUpstreamWatchTests` reports whether a later GPU
    backward still disagrees with the CPU, and times a depthwise convolution against a dense one to
    report whether MLX still routes them differently. Both pass either way, because a red suite for a
    defect no change here can fix teaches a maintainer to ignore the suite. The backward watch is
    deterministic only in a fresh process, at 0 of 20 on three runs out of three; after a training
    test has run it gave 12, 16, and 20 of 20, because the trainer leaves the cache empty behind it.
    A clean reading therefore prints `not observed in this process` rather than any claim of a fix,
    and the authoritative check is `swift test --filter NFKMLXUpstreamWatchTests` on its own.

- **Whether to own a convolution until MLX fixes it (2026-09-19, analysis, not adopted).** Replacing
  `slow_conv_2D` is reachable without touching C++: a depthwise convolution is a strided gather into
  patches followed by a broadcast multiply and a sum over the window, and a dilated convolution is a
  dense convolution over interleaved sub-grids. Both are MLX ops, both avoid the faulting path, and a
  CPU-only switch on `NFKMLXDevice.currentType` would confine the change to the device that needs it.
  - **The case for.** The faulting path is also 6.98 times the cost of the GEMM path, so a replacement
    plausibly makes CPU depthwise inference several times faster. That argument stands on its own and
    survives an upstream fix.
  - **The case against, which is the reason it is not adopted.** The exposed population is small and
    already has a better route. Evaluation-mode CPU inference does not crash, measured at 0 in 1200
    forwards, so the only consumers at risk are those pinning a *training* run to the CPU, and the
    documented answer for them is to train on the GPU, which is both correct and crash-free. Against
    that, the cost is a convolution reimplementation validated against every shipped model that uses
    a depthwise or dilated convolution, at the package's own standard of measured reference parity,
    plus an im2col materialization of roughly nine times the activation for a 3x3 kernel.
  - **What would change the decision.** A consumer requirement for CPU-only inference of MobileNet
    class models, where the 6.98x would be the point rather than the crash. If it is taken up, it is
    a performance change with a correctness side effect, gated on its own parity run, and removed
    when `UPSTREAM WATCH cpu grouped convolution` reports `APPEARS FIXED`.

- **Upstream reports: one withdrawn, one without a reproduction (2026-09-19, revised 2026-09-20).**
  The gradient report is withdrawn, because mlx core 0.32.0 already fixes what it describes. The
  convolution crash has no script upstream can run: the same workload in Python, with training mode,
  depthwise and dilated convolutions, a backward pass and an optimizer step, 12 steps at 256x256 on
  the CPU stream, killed 0 of 40 processes on core 0.31.1 and 0 of 40 on 0.32.2. Against the Swift
  rate near 5 in 62, 0 of 40 has a probability near 0.036, which is evidence against a
  Python-reachable defect rather than noise. It does not say where the fault is. It does say that a
  report belongs to mlx-swift rather than mlx, and that it waits on a standalone Swift reproduction.
  The text below is kept for that report.
  - **Withdrawn, kept for the record.** Build `NFKRVMBackbone(NFKMLXRVMConfiguration.tiny)`,
    call `train(false)`, feed `[1, 32, 32, 3]`, take the stem and the first four blocks, and use
    `(out * out).mean()` as the loss. Call `valueAndGrad` 25 times in one process on the GPU. The
    first norm is 1.42912e-07 and 24 of the remainder take 11 distinct values near 0.127 and 0.377.
    `MLX.Memory.cacheLimit = 0` or `MLX.Memory.clearCache()` before each call makes all 25 return the
    first value; `Stream.gpu.synchronize()` does not. Materializing the parameters before the call,
    or evaluating the returned loss value alongside the gradient rather than the gradient alone, also
    makes all of them correct, so how much of the lazy graph is evaluated is part of it. Filling the
    cache with buffers set to 0.0, 1.0, 1e3, or 1e6 leaves the wrong value unchanged at 0.127309, so
    the gradient is not reading those bytes. The CPU returns 1.42553e-07 every time and
    central finite differences confirm it at ratio 1.000. `NFKMLXBufferCacheGradientTests` holds it in
    runnable form. Note against [ml-explore/mlx#3689](https://github.com/ml-explore/mlx/issues/3689)
    that this reproduction uses stock `MLXNN` through `valueAndGrad` with no custom extensions and no
    aliased snapshot buffers, which is the ground on which
    [PR #3688](https://github.com/ml-explore/mlx/pull/3688) was closed.
  - **`slow_conv_2D` faults on unmapped memory.** Run a training-mode forward of a MobileNetV3-style
    net with depthwise convolutions on the CPU stream, repeatedly, in one process. About one process
    in ten dies in `slow_conv_2D<float>` on `scheduler::StreamThread::thread_fn`, as SIGSEGV
    `KERN_INVALID_ADDRESS` or SIGBUS `KERN_PROTECTION_FAILURE`. Evaluation mode does not reproduce it
    at 1200 forwards. Setting `cacheLimit = 0` raises the rate, which points at buffers being returned
    to the system while the CPU stream still reads them.

- **The composed backward is what moves, not any one kernel (2026-09-19).** Following the entry
  above, the gradients were compared directly rather than through a training curve, on an M1 Max
  (macOS 26.6.2, Xcode 27, mlx-swift 0.31.6). What the comparison settles, and what it does not:
  - **No single kernel is at fault.** A plain convolution, a depthwise convolution, a grouped
    convolution, a `BatchNorm` in training mode, and a `Linear`, each on its own, give a bitwise
    identical gradient on repeat on both devices, and the two devices agree to five or six digits.
    So do a squeeze-excitation block, a whole inverted residual with one, a recurrent gate from a nil
    state, and stacks of up to sixteen convolution-and-normalization pairs. `NFKMLXGradientDeterminismTests`
    keeps that set as a probe.
  - **The forward is far steadier than the backward, and the same 66 of 1024 output pixels sit inside
    the clamp every time.** **Superseded in part:** "exact" came from three readings. A GPU forward is
    exact while no backward has run in the process, and a CPU forward takes four distinct values over
    180 builds. The backward still moves by a factor of a million, which the forward never approaches.
  - **The composed backward is not.** For the same net at the same seeded weights, the CPU gradient
    norm repeats as 2.9022650575922 to fourteen digits, while the GPU returns 7.17, 57.6, 295.5,
    385.2, 67.0, 28.2, 327.5, and 497.1 across runs and processes. In evaluation mode the CPU repeats
    0.14247507032592 while the GPU ranges 0.1425 to 8.25. The values hold no infinities and no
    not-a-numbers; the GPU simply reports a different, plausible-looking gradient each time.
  - **The loss this was found on is also ill-conditioned, which is a separate fact.** The matting
    net's alpha is a clamp rather than a sigmoid, and at random initialization 958 of 1024 pixels sit
    on the floor, where they contribute exactly nothing. The whole gradient comes from the remaining
    66. That makes the surface kinked, which is why a finite-difference probe cannot arbitrate here:
    stepping along the CPU's own gradient direction implies a true norm of at least 0.98, and
    stepping along a GPU run's implies 0.37. Two contradictory bounds mean the function is not
    differentiable at that point, not that one device is right.
  - **Answered by the entry above.** The CPU is the accurate device, arbitrated on a graph with no
    clamp and no kink, where central finite differences along the CPU's own gradient direction give
    ratios of 0.968, 0.9996, and 1.000 at steps of 1e-2, 1e-3, and 1e-4. The defect belongs to mlx
    core and 0.32.0 fixes it. MLX's buffer cache is involved and the mechanism is not identified:
    reclaiming the cache makes a lone backward accurate, and holding the cache limit at zero is what
    a training loop needs. The clamp reading above stands as a separate fact about that test's
    conditioning, and is not what made the gradients move.
- **The GPU backward of a convolution wider than 16 taps returns a wrong input gradient (2026-09-25).**
  Measured in Python mlx 0.32.2 (the core the package pinned until 2026-12-26) against the CPU, then confirmed in Swift.
  - **The fault.** `conv1d`, `conv2d`, and `conv3d` on the GPU compute the gradient with respect to
    their input wrongly when the convolution runs at stride 1 and a kernel axis has 17 or more taps.
    The forward and the weight gradient stay exact. The channel counts that fail follow no rule the
    measurements support: a multiple of 16 is not required (`conv2d` 1×17 with 8 → 24 channels reads
    0.92), and 16 → 8 is exact. A stride above 1 on any axis was exact in every probe, and so was every
    transposed convolution. Dilation does not help (`conv1d` 17 taps at dilation 2: 0.09); a 9-tap
    kernel at dilation 3 is exact, so the count is taps, not span. 9×9 and 11×11 kernels are exact.
  - **Measured readings (cosine against the CPU).**
    - `conv1d`, 48 channels, 173 frames: 16 taps 1.0, 17 taps 0.969, 128 taps 0.881.
    - `conv1d`, 128 taps, 32 frames: 0.10.
    - `conv1d`, 32 taps, by channel count: 8 and 24 exact; 16, 32, and 48 at 0.91.
    - `conv2d` with a 17- or 31-tap axis: 0.63 and 0.04.
    - A depthwise `conv1d` of 31 taps over 1024 channels: exact.
    - `conv3d` 1×1×17: 0.88; 17×1×1: exact.
    - The trained models' own geometries (2026-09-30): Wav2Vec2's position convolution 0.041 fused;
      Basic Pitch's 3×39 contour convolution (8 → 8 over `[2, 172, 264, 8]`) 0.959; MarbleNet's
      depthwise 17- and 29-tap and W2V-BERT's depthwise 31-tap: exact.
  - **How it shows in a training run.** Every parameter after the convolution matches the reference,
    because its gradient needs only the forward and the output gradient. Only the parameters before it
    drift, because their gradient crosses the convolution's input gradient.
  - **Where it was found.** Wav2Vec2's 128-tap, 16-group position convolution. The feature projection
    and `masked_spec_embed` sit before it, and their first-step gradients read 0.997 and 0.99986
    against transformers, while every encoder and head parameter read 0.99999999.
  - **The workaround.** Sum convolutions over kernel slices of at most 16 taps, each over the input
    window it reaches, after an explicit zero pad
    (`NFKWav2Vec2WeightNormConv.groupedConvolution`). The forward is unchanged up to summation order.
    The input gradient matches the CPU at 1 − 1e-12, and the Wav2Vec2 gradients then read 0.99999997
    or better.
  - **The package-wide fix (2026-09-30).** `NFKMLXGradientSafeConvolution.convolve` is the sliced form
    for any rank, padding, dilation, and grouping. `install(in:)` swaps every stride-1 MLXNN `Conv1d`,
    `Conv2d`, and `Conv3d` (and the package's `NFKConv1d` / `NFKConv2d`, keeping their round-once
    arithmetic) with a kernel axis above 16 taps for a sliced subclass carrying the same parameters,
    frozen state, and mode; `restore()` copies the trained values back and returns the originals.
    `NFKMLXTrainer` installs it for every run, so every recipe and any caller of the trainer gets the
    right gradient, and inference never changes. An affected convolution in a plain property cannot be
    swapped, and the run throws naming it. The swap keys on stride and tap count alone, so it also
    slices convolutions the GPU happens to get right (the depthwise ones), which costs speed and nothing
    else. Wav2Vec2's own sliced module predates it and stays.
  - **Rule for recipes.** Train through `NFKMLXTrainer` / `NFKMLXFineTune.run`. A test or loop that
    calls `valueAndGrad` directly installs the swap around it.
  - **Rule for gradient tests.** Compare magnitudes as well as directions. A cosine between one-value
    parameters is 1 whenever the signs agree: Basic Pitch's two upstream parameters, `log_norm.weight`
    and `log_norm.bias`, passed a cosine check on 2026-09-25 while their gradient crossed a convolution
    the GPU got wrong.
  - **Rule for probes.** Probe at the release's own geometry. A 4-tap probe of the same code passed.
  - **Tooling.** `~/.inferkit-validation/mlxvenv` holds Python mlx 0.32.2 with torch, for op-level
    checks like this one without a Swift build.
- **The GPU weight gradient of a long 2-D transposed convolution is wrong (2026-10-01).** Measured in
  Swift against the CPU and against the closed form `dW[k, c] = Σ x[t, c] · g[4t + k]`.
  - **The fault.** `NFKDemucsConvT1d` builds a 1-D transposed convolution as `ConvTransposed2d` with a
    `(k, 1)` kernel over a singleton width. On the GPU its weight gradient goes wrong once one example's
    first spatial axis passes 8,192 positions. The forward and the input gradient stay exact, so only
    that layer's own parameters drift. The length is per example: a batch of 16 at 1,000 positions is
    exact, one example at 10,000 is not. MLXNN's `ConvTransposed1d` is exact at the same geometry, and so
    are strided and stride-1 `Conv1d` at 64,000 positions.
  - **Measured readings (relative error against the CPU, 48 → 1 channels, kernel 8, stride 4).**
    8,000 positions exact; 8,192 0.004; 10,000 0.44; 16,000 0.69; 32,000 0.98. 48 → 4 and 48 → 48 at
    16,000: 0.70. 8 → 1 and 4 → 1 at 16,000: exact. Kernel 4, stride 2 at 16,000: exact.
  - **Where it was found.** The denoiser's output layer reads 16,000 positions per second of 16 kHz audio.
    Its L1 gradient read 45% off facebookresearch/denoiser while every upstream gradient matched to 5e-6.
  - **The fix.** `NFKDemucsConvT1d` computes its training pass with `convTransposed1d` over the same weight
    squeezed to `[out, kernel, in]`; inference keeps the 2-D form and the parameter layout is unchanged.
    The GPU weight gradient then matches the CPU to 1.8e-6. Conv-TasNet's decoder is the same layer.
    The layer now computes by mode, so every network holding it (Demucs and the denoiser, Conv-TasNet,
    HiFi-GAN, the Music 3 vocoder, SNAC, DAC) calls `train(false)` in its initializer, as "A module
    starts in training mode" requires; without that, inference took the training form.
  - **Rule for training parity tests.** Hold gradients to the reference's, not Adam's first update. That
    update is close to `sign(g)` for every element, so its cosine counts sign agreement and showed the
    45% error as a 0.94 cosine with a norm ratio of 1.
- **`leakyRelu` passes the whole gradient at exactly zero, where torch passes the slope (2026-10-02).**
  MLXNN's `leakyRelu(x, negativeSlope:)` differentiates to 1 at `x = 0`; torch's `leaky_relu` backward
  takes `x > 0 ? 1 : slope`, so it gives the slope there. `relu` agrees with torch (0 at zero). The
  forward is identical. Only an input that is exactly zero differs, which a normalized activation rarely
  is; an unnormalized one fed by zeros can be.
  - **A related tie that does occur.** An activation input within a float32 step of zero can land on
    opposite sides in two implementations, and its gradient then differs by the slope's factor. Behind a
    BatchNorm in training mode, the normalization's backward spreads that one element's difference over
    its channel through the mean terms. RetinaFace's released weights have one such element in
    stage 1.3's depthwise normalization (input +1.8e-7 here, −7.7e-7 on the CPU): it moves every gradient
    upstream of it by 4e-4 to 9e-4 while the same backward on random weights lands at the float32 floor.
    Which element ties depends on the rounding: under MLXNN's batch statistics it was one in stage 2.3.
  - **Rule for training parity tests.** Localize a gradient gap with seam gradients before reading it
    as a port defect, and keep a control on random weights, which a real backward difference fails.
    Where the reference can record its float64 activation signs, pin them (`mlx-training.md`, "A
    rounding tie at an activation is pinned").
- **MLX's CPU reductions accumulate in order in float32, so the CPU is not a precision reference for a
  training-mode gradient (2026-10-02).** Measured in Python mlx 0.32.2 on a transcription of RetinaFace
  mobile0.25 with random weights, two 160×160 inputs, BatchNorm on batch statistics, and a sum-of-squares
  loss over the three heads, against the same graph at float64 on the CPU with a hand-written convolution.
  - **The readings.** The GPU lands 1.5e-5 to 1.7e-5 from float64 in every layer. The CPU lands 1.6e-3 to
    1.9e-3 in the backbone and 4e-5 in the heads. Both devices are bitwise reproducible run to run. The
    Swift port reads the same split (stem 1.3e-2 on the CPU, 1.4e-5 on the GPU, against torch float64).
  - **The cause is one activation on the wrong side of a kink.** Of 1,451,200 LeakyReLU inputs, exactly one
    changes sign on the CPU; its float64 value is −4.5e-6. Forcing that element onto the float64 branch
    brings the CPU to 5.6e-5. Behind a training-mode BatchNorm one flipped element moves every gradient
    upstream of it by roughly one over the square root of the activation count. The GPU gradient jumps the
    same way when its input is perturbed: 2e-5 at a relative perturbation of 1e-7, 1.1e-2 at 1e-6.
  - **The CPU's forward is what puts it there.** `strided_reduce` in `mlx/backend/cpu/reduce.cpp` adds each
    output's elements one after another into a single float32 accumulator. A channel-last BatchNorm reduces
    over the leading axes and takes that path. The mean over 2×80×80 values per channel is 2.6e-6 from
    float64 on the CPU and 1.1e-7 on the GPU, and the forward activations drift about four times further
    from float64 on the CPU than on the GPU. Accumulating the BatchNorm statistics in float64 on the CPU,
    with MLX's own convolution unchanged, brings every gradient to 1.3e-5 to 1.7e-5, the GPU's level.
  - **Swapping a convolution can hide it.** A hand-written convolution in any one of several depthwise
    layers also brought the CPU to the floor. It moves the forward's rounding, so the near-zero element
    lands on the float64 side. No convolution and no backward kernel is wrong: each primitive agrees across
    the devices to 1e-7 to 2e-6, and evaluation mode, which has no batch reduction, agrees to 2e-6.
  - **FRCRN's output-side 1×1 convolution gradient, 25 times worse on the CPU than on the GPU, is the
    same reductions.** On the release it read 4.0e-4 from float64 on the CPU and 1.6e-5 on the GPU,
    through nearly dead BatchNorm channels that magnify a statistic's error by up to `1/√ε`.
  - **The fix for a BatchNorm is `NFKTorchBatchNorm`'s staged statistics.** It sums the statistics one
    axis at a time in the corrected two-pass form and broadcasts them back one axis at a time, so the
    backward's reductions are staged too. On a channel of 64,000 values at 0.3 varying by 1e-4, its
    normalized output lands 4.7e-8 from float64 on both devices, against 0.14 for MLXNN's `BatchNorm` on
    the CPU and 2.3e-4 on the GPU (`NFKMLXStagedBatchNormTests`). FRCRN builds it: its
    output-convolution gradient lands within 1.5e-6 of float64 on the CPU, and its first UNet's GPU
    gradients moved from 4.3% to 0.27%. RetinaFace builds it too: its random-weight control's CPU
    backbone gradients moved from 4% to 5% to within 1.6e-5 of float64. Every normalization a recipe
    trains builds it (`mlx-training.md` lists them), and `NFKBasicPitchBatchNorm` takes the same
    statistics with TensorFlow's running-statistics rule.
  - **Rule.** Hold a training-mode gradient to the reference's float64. A float32 gradient through
    MLXNN's batch statistics is a coarser sample on either device, and the CPU's is the coarser of the
    two. A CPU comparison stays valid for a single operation or a graph without batch reductions, which
    is what the gradient-safe convolution and denoiser tests compare. Any training parity test with
    kinked activations needs the seam-gradient localization and random-weight control of the
    `leakyRelu` entry above.
- **A lazily converted float32 load can pass the GPU watchdog under swap (2026-09-24).** A release
  loaded at `.float32` converts each stored array lazily, so nothing evaluates until the first
  forward, and that one evaluation carries every file read, every conversion, and the forward itself.
  `testGemma3LargerSizePrefixesMatchTheReferenceAtBothPrecisions` ran this way inside the full check's
  shared xctest process with about 5 GB in swap, and the process ended with
  `kIOGPUCommandBufferCallbackErrorTimeout`. The same test run alone had passed. The model's compute
  is small, so the command buffer's time went to faulting pages back in. Evaluating the weights one
  array at a time on the GPU is not enough: the Gemma 3 test still timed out that way with 6 GB in
  swap, and the Qwen3 cut test timed out running alone. The fix is to load and convert on the CPU,
  which has no watchdog. `loaded(onCPU:)` in `NFKMLXBFloat16ParityTests` does this for a release
  its loader leaves partly lazy (a mixture's per-expert tensors, paged experts), one array at a time
  inside `Device.withDefaultDevice(.cpu)`. A dense release's loader reads every tensor before it
  returns, so its float32 load evaluates on the GPU with no file read in the command buffer: the
  seven dense cut tests went from 165 s to 84 s with every VALIDATION line identical (2026-10-09).
  The cast is exact on either device, so every recorded cosine reproduces to the last digit. Five
  cut tests that used it passed with 4.6–5.8 GB in swap. Each such test also releases one net (an
  `autoreleasepool`, then `Memory.clearCache()`) before loading the next. A test whose peak is in
  the tens of gigabytes runs in its own process, not in the shared suite. Sa2VA's InternVL loader
  hit the same timeout loading Sa2VA-4B at float32 after the backend test in the S–Z chunk. It now
  reads through `NFKMLXReleaseWeights.arrays(inDirectory:converting:)`, which evaluates in groups of
  about 256 MB; at float32 the conversion is the identity, so the groups carry file reads and no GPU
  work, and the chunk passed (473 tests, 20.5 GB peak). A converting bfloat16 load reads each group
  in one evaluation and casts it on the GPU in the next (2026-10-06).
- **A cached MLX slice holds its source's whole buffer (2026-10-06).** A slice, and `copy`, share the
  source array's buffer (`Copy::eval` calls `copy_shared_buffer`), so a streaming cache that keeps the
  last frames of an input as a slice keeps the entire input alive until the slot is replaced. The Wan
  VAE stored each causal convolution's trailing frames this way and built every chunk into one lazy
  graph. The released Wan 2.1 1.3B decode of 17×480×832 frames reached an MLX peak of 36.1 GB beside
  16.7 GB of resident weights, and the end-to-end run peaked at 33.8 GB on a 32 GB machine. `NFKWanCache`
  now stores `(x * 1).asType(x.dtype)`, the reference's `clone()`, and the decode evaluates each chunk
  with its cache. The end-to-end peak fell to 28.7 GB with every parity figure unchanged. The cost that
  remained in each chunk is the convolution workspace of the next entry.
- **A 3-D convolution keeps every temporal tap's workspace until its command buffer completes
  (2026-10-07).** MLX runs a stride-1 `conv3d` with a short temporal kernel as one 2-D convolution per
  tap (`small_kd_conv_3D_gpu`), and each tap's buffers stay in the command buffer's `copies` until it
  completes. A 3×3 2-D convolution whose input and output channels sum to 256 or more takes the Winograd
  path, which sizes its buffers from `recommendedMaxWorkingSetSize` (`winograd_batch_step`). Measured on
  the Wan 2.1 decoder, one four-frame 480×832 chunk:
  - a residual block at 240×416 with 192 channels → 12.3 GB of workspace on a 292 MB output;
  - a residual block at 480×832 with 96 channels (implicit GEMM) → 8.2 GB on a 585 MB output;
  - one causal convolution there → 3.96 GB, against 1.46 GB for a bare `conv3d` of the same padded
    input, the rest being the cache concatenation, an explicit spatial-pad copy, and a lazy cache copy
    that kept the input alive.
  `NFKWanCausalConv3d` now runs and evaluates one output frame at a time, passes its spatial padding to
  `conv3d`, and evaluates its cache copy when it stores it. The chunk's working memory fell from 13.8 to
  10.3 GB and the 240×416 block's from 12.3 to 3.4 GB, with the output bit-identical and the warm full
  decode at 23.9 s against 25.2 s. `Memory.peakMemory` counts active buffers only. A process footprint
  also counts MLX's buffer cache, which held 5.7 GB of freed buffers after umT5's load and encode until
  the Wan generator cleared it after its text stage. A batch of frames through one 2-D convolution
  holds its workspace the same way: the Wan resample upsampled a chunk's four frames to 480×832×192
  and convolved them as one batch through Winograd, about 6.1 GB. `NFKWanResample` now resamples,
  convolves, and evaluates each frame on its own. That step fell to 2.0 GB, the 240×416 upsampler from
  3.9 to 1.3 GB, and the chunk from 10.3 to 7.3 GB, with the decode bit-identical. The encoder's
  stride-2 resample runs each frame the same way and moved the Wan 2.1 latent cosine in its last
  digits, 0.9999999999999988 to 0.9999999999999998. The released end-to-end run peaked at 25.6 GB.
  Each causal convolution then held its six-frame joined input and its four frame outputs beside their
  concatenation. It now reads each output frame's window as a view of the chunk, joining only the windows
  that reach into the cached frames, and writes each frame into one output by slice update. A
  full-resolution residual block fell from 4.7 to 3.8 GB and the chunk from 7.3 to 6.4 GB, with the
  decode bit-identical, and the end-to-end run peaked at 24.6 GB. What remains in that block is its
  input, kept for the residual add, and the RMS norm's temporaries.
  The block now computes `silu(norm(x))` one frame at a time into one output, which is exact because the
  norm reduces over channels alone, and drops its first convolution's output before the second runs: in
  a debug build a reassigned `var` holds the old array until the assignment completes, which is through
  the whole second convolution. The block fell to 2.6 GB and the chunk to 4.8 GB, bit-identical. The
  end-to-end footprint stayed at 24.6 GB, within the sampler's 1 GB step.
- **Under MLX's default limits, freed memory stays in MLX's cache (2026-10-07).** The
  default cache limit is the memory limit (31,129 MB on a 32 GB M1 Max), and the allocator trims the
  cache only when active plus cached memory reaches about 0.95 × `recommendedMaxWorkingSetSize`
  (about 24.3 GB here). Releasing a model therefore lowers `Memory.activeMemory` and leaves the process
  footprint where it was: dropping Wan's 10.8 GB umT5 after the encode took the MLX active peak from
  23.8 to 17.8 GB, the cache after a clip from 7.3 to 18.3 GB, and the footprint peak only from 24.9 to
  24.4 GB. Once working memory sits below the trim point, the trim point is the footprint. A cache cap
  (`NFKMLXGPU.applyStandingLimits()`) is what makes a release show: with both, the peak was 17.8 GB and
  the footprint between clips 6.4 GB. `Memory.peakMemory` never shows this; read `phys_footprint`.
- **A 1024 × 1024 autoencoder decode under MLX's default limits grows the cache to 25 GB (2026-10-15).**
  FLUX.1's decoder in bfloat16, decoded three times on a 32 GB M1 Max: 8.3 and 12.6 s with the cache
  kept (25.28 GB of cache), 3.9 s with the cache cleared at each staging point. The timing class's
  rounds at that size ended in a GPU command-buffer timeout. Under `NFKMLXGPU.applyStandingLimits()`
  the decode takes 3.32 s and 13.5 GB as one graph, 3.93 s and 8.4 GB staged. Evaluating intermediates
  step by step lowers the peak but leaves the cache growth, so the cache cap is the fix and staging
  (`NFKSDDecodeStaging`) applies only when the estimated one-graph peak exceeds the GPU memory left.
- **A Swift `[String: _]` merges canonically equivalent keys.** `é` and `e`+U+0301, `ड़` and `ड`+`़`, two
  orders of the same Arabic marks: one Dictionary key, where SentencePiece, `tokenizers`, and every HF
  tokenizer see distinct byte strings, and a vocabulary carries both. A bridged `NSDictionary as?
  [String: Int]` looks up literally while a native Dictionary looks up canonically, so the same code
  behaves differently by how the table was built. Key tokenizer tables by `[UInt32]` scalar sequences
  and read JSON vocabularies through `NSDictionary` into pairs. A dictionary literal with both
  spellings is a duplicate-key fatal error. Found by the 2026-10-02 translation language probes.
- **A Metal kernel binds an input of fewer than 8 elements in the constant address space (2026-10-20).**
  `MLXFast.metalKernel` declares such an input `const constant`, so a kernel that names its pointer
  `device const float*` fails to build. `torchPackedSoftmax` passes an 8-element placeholder when a frame has
  no reference keys and declares its row pointers `auto`.
- **A footprint start can count memory MLX has already released (2026-10-16).** `NFKMLXLoadFootprintTests`
  read its start after `clearCache()` and a footprint steady for 200 ms, and the narrowing test failed
  its guard about once a run, alone too (2 of 7 on 2026-10-14; `cc42-rerun2` failed in a fresh process
  running that one test in 0.99 s). Every failing reading has the start raised by what the test had
  just freed, the rise over the load short by the same amount, and the end where a passing run ends:
  - narrowing f32 → bf16: passing start 21 to 23 MiB, peak and end 1280 MiB above it; failing start
    1046 to 1047 MiB (1611 in one full-suite run, over a 587 MiB baseline), peak and end 256 MiB above it.
    The end is 1302 MiB either way, so the extra 1024 MiB (one shard of the synthetic release) was
    gone by the end.
  - stored type: passing start 23 to 26 MiB, peak 2049 MiB above it; failing start 1880 MiB (CC#44),
    peak 193 MiB above it, the end again about 2072 MiB.

  MLX's buffer cache cannot account for the narrowing case: it reuses a cached buffer only below twice
  the request (`BufferCache::reuse_from_cache`), so the writer's 64 MiB float32 buffers cannot hold the
  32 MiB bfloat16 results, and memory still cached at the start would still be there at the end. The
  start counted memory MLX had already released, which left the footprint, or was taken over, during
  the load. Which of the two Metal does is not measured. A steady footprint does not show it, since the
  footprint holds level until the release lands. The class now starts a measurement only when the
  GPU and CPU streams are drained, MLX's cache reads 0, the footprint has held for 200 ms, and the
  footprint less MLX's active and cached bytes is within 64 MiB of the lowest level the class has read
  after a warm-up; past 30 s it fails naming the cache, the footprint, and the unowned bytes. Any
  footprint measurement taken after freeing large MLX arrays needs the same check. Its printed line adds
  the start's bytes beside MLX's own.
- **MLX's GPU error function reads high for arguments from 0.93 to 2 (2026-10-24, up to core 0.32.4).**
  Core 0.32.5 fixes it. The Metal `erf` takes Norbert Juffa's polynomial and finishes with `-expm1f(r)`. That `expm1f`
  (`kernels/expm1f.h`) reduces its argument as `fma(j, -6.93145752e-1f, a)`, the high part of `ln 2` alone,
  and drops the low-part step `fma(j, -1.42860677e-6f, f)`. The remainder is off by `|j| · 1.4e-6`.
  - **The readings, in units of 2⁻²⁴ against float64 on a 400,001-point grid.** Mean error +9.0 from 0.928 to
    1.25, +5.2 to 1.5, +2.3 to 2, under 1 elsewhere. torch's float32 `erf` stays within ±2.1 mean in every bin.
    The CPU stream computes the Abramowitz–Stegun polynomial torch's vectorized kernels use. On a float64
    array the CPU `erf` still evaluates that polynomial in float32, so it is no float64 reference.
  - **What it does to a gradient.** MLXNN's `gelu` lands 2.0e-7 from float64 on standard-normal inputs and
    its gradient 1.6e-7, against torch's 8.8e-8 and 9.9e-8. The error is a bias, so a gradient summed over
    many positions behind a GELU collects it. HT Demucs's dilated branches sum over every frame and
    frequency: the bias ahead of each branch's norm stood at 2.7 times the reference float32's distance
    from float64 in one isolated branch.
  - **The fix for a trained float32 GELU is `NFKReferenceRounding.torchTrainableGELU`.** The forward is the
    torch-polynomial kernel `torchGELU` uses. The backward is torch's `GeluBackward`,
    `dy · (x · φ(x) + Φ(x))`, in a second kernel, since the polynomial's own derivative lands 3.7e-7 away.
    Both land at torch's distance (`testTrainableGELUHoldsFloat32Accuracy`, which also probes the bias).
  - **Rule.** A training parity gap behind a GELU, `erf`, or `expm1` is checked against this bias first.
  - **Every erf GELU in the package is `NFKReferenceRounding.gelu`.** A float32 input takes
    `torchTrainableGELU`, and a half-precision input takes `torchGELU`. MLXNN's `gelu`, a `GELU` module's
    call, and a bare `gelu(` appear nowhere else in the sources, and `NFKMLXReferenceGELUTests` holds the
    sources to it. The tanh forms (`geluTanh`, `geluNew`) and `quickGELU` call no error function.
  - **A 1×1 convolution's weight gradient over a large map loses digits.** MLX computes it as one matrix
    product over every position, whose split-K slices add in order into float32. At 536,648 positions (two
    518-pixel maps) it lands 3.0 to 4.2 times as far from float64 as torch's CPU gradient.
    `NFKMLXStagedReduction.pointwiseConvolution` sums each image row, then the rows, and lands at a fifth of
    torch's distance on synthetic maps of that size. On Depth Anything's metric fine-tune it takes the head's
    output gradient from 3.59 to 1.3 times the reference's float32 distance. A 3×3 convolution's weight
    gradient at the same size lands at 2.7e-7, where torch's CPU lands at 8.1e-6.
  - **MLX's `expm1` carries the same reduction.** It reads 25 to 155 units of 2⁻²³ high (relative) wherever
    `|x|` exceeds `ln 2 / 2`, by an emulation of the kernel that reproduces the error-function readings above
    bin for bin. The one array call, MetricGAN+'s `expm1(mask * features)`, takes `torchExpm1`, Sleef's
    `expm1f` as torch computes it. Reported upstream as ml-explore/mlx#4765.
  - **ml-explore/mlx#4780 restores the low-part step (merged 2026-10-31).** Core 0.32.5
    has it: MLXNN's `gelu` gradient lands 4.31e-8 from float64, and the `erf` mean error from 0.94 to 1.25 is
    -0.06 units. `testTrainableGELUHoldsFloat32Accuracy` holds both there, and its control is a gradient four
    units off. `torchExpm1` and the GELU
    kernels stay, because they reproduce torch's kernels bit for bit and the fixed MLX kernel is a
    different algorithm.
  - **torch 2.13 changed its float32 error function.** From 2.13 on, the exponential inside
    `Vectorized<float>::erf` on NEON is `vexpq_f32_u20` instead of Sleef's `expf`, and a 4-lane vector holding
    an argument beyond 87.34 takes Sleef's for all four lanes. The GELU kernels take torch 2.13's exponential
    with the same 4-lane fallback, and their GELU and gradient match torch 2.14 bit for bit at float32 and on
    every bf16 and float16 input. torch 2.2 to 2.8 round about 7% of float32 values one or two units apart at
    the same distance from float64, and 3 float16 gradients. Every record `run_reference.py` writes names its
    torch release in the safetensors metadata (`torch`).
  - **Metal fuses `a * b + c` written in one expression.** Each reference kernel compiles under
    `#pragma METAL fp contract(off)` (`NFKReferenceRounding.metalContractOff`), so a multiply and an add fuse
    only through `fma`, as torch's vector code fuses them.
- **Float64 on the CPU: a gradient copies its evaluated inputs on the GPU (2026-10-27, mlx-swift's mlx 0.32).**
  MLX's CPU computes float64 for matrix products, reductions, `rsqrt`, `sqrt`, `var`, `take`, and their
  gradients. It has no float64 convolution, so a float64 convolution is one matrix product per kernel tap
  (`NFKFloat64Convolution`). `Device.withDefaultDevice(.cpu)` is a Swift task-local value: every operation
  Swift issues takes it, and the C++ core never sees it.
  - **The failure.** `vjp` and `grad` pass each primal through `make_tracer`, which copies it on the stream of
    the operation that produced it, or, for an array with none, on `default_stream(default_device())`, the GPU.
    A module's parameters are evaluated arrays with no producing operation, so `valueAndGrad(model:)` and
    `vjp` over float64 parameters abort the process with "float64 is not supported on the GPU" (`closure.cpp`,
    `transforms.cpp`). A float64 forward runs; only the gradient fails. An explicit float64 cotangent alone
    does not help.
  - **The fix.** Pass primals produced inside the CPU scope, `parameters.map { $0.1 * 1 }`, so each copy takes
    the CPU stream of its multiply, and call `vjp` with a float64 cotangent.
    `testStyleTransferTrainingMatchesTheReference` takes the style network's float64 gradients this way and
    lands within 5.4e-12 of torch's float64.
  - **Probing it from Python.** `mx.array` of a float64 NumPy array rounds to float32 unless `dtype=mx.float64`
    is passed, and an operation without `stream=` (a slice, `mx.ones`) runs on the default GPU. Either makes a
    CPU probe read wrong.
- **MLX's CPU `exp` and what is made of it are not float64 (2026-12-25, mlx-swift's mlx 0.32).** `simd::exp` rounds its
  input to float32, so on a float64 array `exp`, `sigmoid`, and `softmax` return float32 digits in a float64 array, as
  `erf` does. `layerNorm` casts to float32 outside the GPU. `pow`, `tanh`, `log`, `expm1`, `sqrt`, and `rsqrt` compute in
  float64. `NFKFloat64Layers` holds the exponential, the sigmoid, the softmax, the exact GELU, and the layer
  normalization made of those. A float64 step that takes MLX's own forms carries float32 rounding, so its miss does not
  tell rounding from a difference in the arithmetic. A constant needs the same care: `1 / sqrtf(n)` is a float32 value.
- **A custom function with a gradient crosses streams on every call (2026-11-04, mlx-swift's mlx 0.32).**
  mlx-swift runs every operation on GPU and CPU streams it takes from its own pool, never on the C++ core's
  per-thread default stream. MLX's `custom_function` places the `stop_gradient` of each output and the
  `CustomTransforms` node that carries the gradient on that C++ default stream.
  - **The cost.** Each call of a `CustomFunction` with a `VJP` waits on a fence into the C++ stream and another
    back: about 0.5 ms of wall time on an M1 Max, whatever the input's size. A chain of 64 `torchSiLU` calls
    over 17,408 values took 34 ms against 3.6 ms for MLX's `silu`. A function with no `VJP` builds no node and
    costs nothing extra. Through the Qwen3.8 27B decode step's 112 SiLU calls this was over half of each token.
  - **The fix.** `NFKMLXCustomFunction.make` sets the C++ default stream to the caller's stream
    (`StreamOrDevice.default`) for the call and restores the previous one after it. The same chain then takes
    5.4 ms. Every custom function in the package is made through it; a new one is too.
- **A recomputed block's backward needs two orderings to hold one block at a time (2026-11-21, mlx-swift's mlx
  0.32).** A block recomputed in the backward pass (MLX's `checkpoint` built as a custom function whose
  backward reruns it) leaves MLX's scheduler free on two points:
  - The rerun depends only on the block's saved input, so it can run ahead of the backward of the block after
    it, and several blocks' attention is held together. Reading the primals through `depends` on the output
    cotangents makes it wait.
  - The parameter gradients are side branches the cotangent chain never reads. MLX leaves them until the chain
    ends and holds every block's backward intermediates for them. Making the input cotangents the backward
    returns depend on the parameter gradients forms each block's before the block below it starts.

  One LoRA step on 8 blocks of TRELLIS's structure flow at its release's geometry (4,096 tokens, MLX peak):

  | Cotangent wait | Parameter gradients first | Peak |
  |---|---|---|
  | yes | yes | 6.032 GB |
  | yes | no | 9.882 GB |
  | no | yes | 18.226 GB |
  | no | no | 9.832 GB |

  With both, the step grows 0.262 GB per block and the released 24-block flow peaks at 7.793 GB, where it was
  19.54 GB with neither. `NFKMLXCustomFunction.recomputed(_:_:)` applies both, and every recomputed block in
  the package runs through it. Moving Wan's and LTX-2's own helpers onto it (2026-11-22; Wan's had the
  cotangent wait, LTX-2's neither) left their losses and gradients bit-identical, plain and recomputed, over
  three steps at each release's geometry in one process (`testRecomputingAtTheReleasedGeometryKeepsEveryStep`).
  The released runs' losses from step 2 on varied between processes with the code unchanged (LTX-2.5's step 2
  read 4.04394 and 4.0451827) until the recipe's seed reached the adapters ("A draw without a key is seeded
  from the clock"); two processes now repeat every step to the bit. The ordering lowered the step peaks of the
  released LoRA runs:

  | Run | Before | After |
  |---|---|---|
  | Wan 2.1 T2V 1.3B, float32, 7,800 tokens, finetrainers | 11.58 GB | 11.03 GB |
  | LTX-2.5 full transformer at 4 bits, 49 frames at 512×320 | 18.67 GB | 17.59 GB |

  Both runs clip the gradient norm, and a clipped trainer step evaluates every gradient together
  (`NFKMLXTrainer`), which addresses the same deferral from the other end; the ordering still took 0.55 GB and
  1.08 GB off them. Wan Animate's recomputation is new with the helper: at its release's geometry a recomputed
  block adds 1.258 GB to a LoRA step and a plain one 15.825 GB (`mlx-models-video.md`).
- **An evaluation inside a gradient's trace keeps everything it computes (2026-11-21).** An array evaluated
  while `valueAndGrad` traces is not detached from its graph, so every array the evaluation reaches stays held
  until the trace ends. TRELLIS's sparse convolution evaluated its sum after each of its 27 offsets to bound
  inference memory; inside the latent flow's training step that held all 24 blocks' forward, and the first step
  outgrew 30 GB within 20 s. The latent flow's convolutions instead order each offset's gather by `depends` on
  the sum before it (`evaluatesEachOffset: false`), with the same arithmetic: the step then peaked at 12.171 GB,
  and at 5.655 GB with the recomputed blocks' backward ordered as the entry before describes.
- **A debug build's encoding cost is not a release build's (2026-11-04).** `swift test` builds mlx's C++ core
  at `-O0` with libc++'s hardening checks, which verify the whole red-black tree of MLX's buffer cache on each
  insert and erase (`std::__tree_sub_invariant`). A token-by-token decoder, which encodes thousands of small
  kernels a token, measures CPU-bound there. A speed figure for a consumer comes from
  `swift build -c release --build-tests -Xswiftc -enable-testing`, then `swift test -c release --skip-build`.
- **`MLX.quantized` ends the process on a setting it does not take (2026-12-23).** `affine_quantize` throws
  for a group size other than 32, 64, or 128, for a bit width other than 2, 3, 4, 5, 6, or 8, and for a last
  dimension the group size does not divide, and mlx-swift's default error handler turns the throw into a
  fatal error. A quantized key-value cache packs its values along the head dimension, so a request's
  `cacheQuantizationGroupSize` of 16, or of 64 on a 96-wide head, stopped the process. The language and
  decoder backends call `NFKMLXKeyValueCache.Quantization.validate(headDimensions:)` on the final options,
  request and load defaults together, before any cache is built. A new caller of `MLX.quantized` on
  caller-supplied settings validates the same way.
