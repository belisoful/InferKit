<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# Sizing a model against the machine

`NFKHardwareProfile` (core, sysctl + Metal) reports what the machine is and what is free. Three
ceilings, and they are not interchangeable: `physicalMemory` is what is installed,
`recommendedWorkingSetSize` is what Metal expects to stay resident and is what a model should be sized
against, and `maximumBufferLength` bounds a single allocation however much of the budget is unspent.
On an M1 Max those read 32 GB, 25 GB, and 18.7 GB. `availableMemory` is live — free, inactive and
purgeable pages on macOS; `os_proc_available_memory` on iOS and tvOS, where the process's own
allowance is the ceiling that actually applies. Every reading degrades to zero or an empty string
rather than throwing, so an unrecognized machine still reports.

`isVirtualMachine` reads `kern.hv_vmm_present`, which a guest of Apple's Virtualization framework
sets. A guest has a Metal device, so the memory readings hold, but paravirtualized hardware fails
inside the frameworks that need the real thing: the VideoToolbox processors report support and then
fail, and some Vision and speech models answer with an internal error or nothing. The tests that need
those key their skips on it; the hosted CI runner is a guest
(`Docs/agent-reference/build-and-verification.md`).

## The residency budget lives in the core

`NFKModelMemoryBudget` (core, `NFKModelMemory.h`, 2026-10-15) is the budget every placement plans
against: 0.85 of `recommendedWorkingSetSize`, rounded down, with a reserve inside it. It is the
same rule `NFKMLXResidencyBudget` has applied since Music 3, now a core type, so a descriptor's memory
estimate, its constraints, and the catalog's build entry need no companion. The residency planner moved
with it (`NFKModelStageFootprint`, `NFKModelResidencyPlan`) with the Swift planner's arithmetic and
refusal sentences; `NFKMLXResidencyBudget` keeps its Swift API and calls through to the core
(`NFKMLXPlannerDifferentialTests` compares the two).

- The reserve scales with the budget (2026-10-17): reserve(budget) = min(4 GiB, budget / 2), the half
  rounded up (`+reserveByteCountForBudgetByteCount:`, the instance's `reserveByteCount`,
  `maximumReserveByteCount` = 4 GiB). A budget of 8 GiB or more (a working set of more than 9.41
  GiB) keeps 4 GiB, so every plan and sentence there is unchanged. A fixed 4 GiB reserve refused every
  model, a 0-byte one included, on a budget at or below 4 GiB: the hosted CI runner (a 4.0 GiB budget,
  52 core tests refused with `NFKModelCatalogErrorDoesNotFit`) and 6 to 8 GB iPhones and iPads. Under
  the scaled rule a model that needs no memory fits every budget a machine reports.
- The refusal sentences print the reserve of the budget they name: at a 6.8 GiB budget "plus a 3.4 GiB
  reserve", at 3.4 GiB "plus a 1.7 GiB reserve".
- `+leastBudgetByteCountHoldingByteCount:` is the inverse: bytes + min(bytes, 4 GiB), at least 1.
  `+leastWorkingSetHoldingByteCount:` is the catalog's `minimumMemoryBytes`: the least working set whose
  truncated budget reaches that, which is (bytes + 4 GiB) / 0.85 from 4 GiB and 2 × bytes / 0.85 below
  it, rounded up. The method steps the ceiling by one where floating-point rounding would leave the
  budget a byte short, so the figure round-trips through `+budgetWithWorkingSetByteCount:`. The scaled
  rule lowered 537 of the 735 `minimumMemoryBytes` figures in `Docs/model-catalog.json` (every stage
  under 4 GiB); the figures above 4 GiB did not move.
- `NFKModelCatalog.memoryBudget` (null_resettable, `NFKModelBuilding.h`) is the budget the build entry
  checks against, `+currentBudget` by default; `NFKInferenceServer`'s estimate route reports its
  `modelCatalog`'s. Tests that build catalog models for other reasons pin a 64 GiB working set on their
  catalogs (and on the shared catalog, restored in `tearDown`), so no core test depends on the memory
  of the machine that runs it.
- A budget of 0 (no Metal device, or an OS that does not publish the working set) admits every load
  and holds nothing resident.
- `NFKHardwareProfile` writes a snapshot (`dictionaryRepresentation`) and reads one back
  (`+profileWithDictionary:`), so `+budgetForHardwareProfile:` and
  `constraintsForHardwareProfile:` answer for a machine the app is not running on. A snapshot carries
  `hasNeuralAccelerators` as read, because the OS half of that gate is the remote machine's.
- The profile gained `isAppleSilicon` (`hw.optional.arm64` on macOS, which stays 1 under Rosetta; YES on
  every other platform), `operatingSystemName`, and `operatingSystemVersion`, the readings
  `-[NFKModelRequirements problemForHardwareProfile:]` checks.

`NFKMLXModelSizing` (companion) turns that into a decision. `parameterCount(of:)` counts a dense
decoder from its geometry alone — counted rather than built, because the point is to answer before
allocating anything and a 27B model cannot be instantiated to be measured — and
`testTheParameterCountMatchesABuiltModule` checks the arithmetic against a module that is built,
across five geometries, which is what keeps the count from being a plausible guess. The cache is
counted at the KEY-value head count, not the query count; grouped-query attention is what makes it
affordable and the wrong reading overstates it twofold on Qwen3.

`fit(of:tokens:precision:budget:)` returns `fits` / `fitsWithinWindow(n)` / `tooLarge(shortfall:)`, and
`options(for:requesting:...)` hands back `NFKMLXGenerationOptions` with `contextWindow` **derived**
rather than guessed — a hand-picked window is a guess about a machine the author was not using. A model
whose weights alone do not fit throws there, because failing at the load is a process kill rather than
an error.

The bandwidth is measured, not tabulated. No sysctl reports memory bandwidth, and a per-chip table
would be numbers copied from somewhere rather than a property of the machine running the code. The
probe reads a large array and times it, which is what a decode step does to the weights. It has to
be big enough: swept on an M1 Max (400 GB/s specified) it reads 40 GB/s at 16 MB, 126 at 64 MB, 158
at 256 MB, 274 at 512 MB, and settles near 330 from 1 GB — below half a gigabyte the launch overhead
and the caches are most of what is timed. The size therefore comes from the working-set budget rather
than a constant. `decodeCeiling` divides bandwidth by the bytes a token reads;
`achievedFraction` inverts it, and a rate above the ceiling means the model is not reading every
parameter, which is what a sparse model doing its job looks like.

The cache is process-wide, which makes test order matter: a suite that measures a small probe first
would have every later reading report that. `resetMeasuredBandwidth()` is why the reporting test
starts by clearing it.

## The four Mac sizes

`Docs/model-memory-tiers.json` is the planner's answer for each catalog variant at its default options on
Macs of 8, 16, 24, and 32 GB, as `residency peakBytes fits|refused`. The working sets are two thirds of the
memory at 8, 16, and 24 GB, which is assumed, and the 26.8 GB an M1 Max with 32 GB reports. They leave 2.43,
5.44, 10.30, and 18.48 GB beside the reserve. `NFKMLXCatalogCompletenessTests` compares the file with the
planner, and `swift run inferkit-catalog tiers --output ../Docs/model-memory-tiers.json` from `InferKitMLX/`
regenerates it. A diff in the file is the list of entries whose fit changed.

## Load overhead

`loadOverheadBytes` in each variant's memory facts is measured: the larger of the load's transient and a
reference request's peak at the default options, as `Docs/model-catalog.md` ("The reference request")
states. `NFKMLXLoadOverheadTests` measures one variant per process from MLX's own peak, and
`Tools/catalog/overhead.py` plans the runs, drives them, and writes `NFKMLXCatalogLoadOverheads.swift`.

- A stored release from the validation store measures the load and the request. The plan matches a
  variant's source repository against `Tools/validation-assets/manifest.json`; `--locations` names the
  releases the manifest does not.
- A variant without a stored release builds on initial values through the registry, which measures the
  request alone. Such a network creates its parameters on first use, so its request runs twice and the
  second run is the one measured.
- A guard thread ends a run when MLX's active memory passes the cap (18 GiB by default), polling every
  20 ms. One allocation can carry a run several GiB past the cap. MLX's memory limit makes the scheduler
  wait and fails no allocation, so it cannot bound the peak.
- A run caps MLX's buffer cache at `NFKMLXGPU.defaultCacheCap`, the cap `applyStandingLimits()` gives an
  app. The figures read active memory, which the cap leaves unchanged. Without it, SGMSE+'s 30 s request
  held 25.16 GB of cache beside a 10.65 GB active peak, and its two reverse steps took 266 s against 14.7 s
  with the cap. The video super-resolution clip at 1280 × 720 held 17.4 to 20.4 GB of cache beside a
  7.2 GB active peak (2026-12-04).
- Records live outside `/private/tmp`, which macOS clears of files untouched for a few days.

Measured 2026-11-11 to 12-05 on an M1 Max with 32 GB: 366 variants measured (156 from stored releases, 210
on initial values) and 31 that take their family's figure. The median overhead is 1.6 GiB. The largest:
NU-Wave 2 15.6 GiB (30 s), Real-ESRGAN ×4 14.5 GiB (1024², ×4), the SD ×4 upscaler 14.2 GiB, MossFormer2 SR
13.3 GiB, HAT ×4, HAT-L ×4, and Real-HAT-GAN 12.2 GiB, Marigold 10.8 GiB, SDXL and its LoRAs 10.6 GiB.

The decoders measured at a 4096-token prefill take 1.9 to 2.4 GiB once the prefill holds one position's
logits and one scan window (`mlx-runtime-gotchas.md`):

| Variant | Before | After |
|---|---|---|
| Granite 4.0-H 1B | 14.5 GiB | 2.4 GiB |
| Nemotron 3 Nano 4B | 17.0 GiB | 2.0 GiB |
| Nemotron Nano 2 9B | one 21 GB buffer | 2.3 GiB |
| Codestral Mamba 7B | 28.9 GB, past the cap | 1.9 GiB |
| Gemma 3n E2B | 8.8 GiB | 2.2 GiB |
| Gemma 3n E4B | 8.2 GiB | 2.3 GiB |

A Qwen3.5 linear-attention layer's cached call keeps a copy of its convolution's last inputs. A slice of the
pass's convolution window held the whole window (the pass's positions times the fused projection's width) in
every linear layer until the next pass. After the 4096-token request the cache holds 439 MB less on the 2B
(18 layers of 24.4 MB) and 780 MB less on the 9B (24 layers of 32.6 MB), each at the residency of its
earlier figure. Qwen3.5 4B and Qwen3.8 27B take the 9B's figure.

| Variant | Before | After |
|---|---|---|
| Qwen3.5 2B, resident | 1.6 GiB | 1.2 GiB |
| Qwen3.5 9B, streamed | 1.9 GiB | 1.2 GiB |

The four with a stale figure are measured past the budget check at the options they were measured at
before, since their old figures refuse them on the measuring machine.

- A release that its own figure refuses on the measuring machine (Qwen3 32B, Qwen3-VL 8B and 32B, Open-Jev
  27B) is measured at the residency it took before its overhead was counted, past the budget check
  (`plan --options`).
- Qwen3 14B is measured at the options its refusal names (5-bit, a 1792-token context), resident: a
  quantized decoder packs its layers as it reads them and never streams (`mlx-companion.md`).
- CLIP is measured through its image and its text input (`run --input prompt`). The text tower's 77-token
  request peaks at 36 to 61 MB, under each size's 1024² image figure, so every CLIP row states its image
  figure.

With the figures, the variants refused at their defaults went from 145 / 80 / 41 / 13 of 409 to
251 / 143 / 98 / 58 of 411 at 8 / 16 / 24 / 32 GB, and with the prefill figures from 252 / 144 / 99 / 58 to
253 / 146 / 98 / 54 of 412, and with the Qwen3.5 figures to 253 / 146 / 97 / 54: Qwen3.5 4B fits resident at
24 GB. Codestral Mamba and Nemotron Nano 2 counted no overhead before theirs was
measured, so each was then refused at more sizes: Codestral at 8, 16, and 24 GB, and Nemotron Nano 2 at
16, 24, and 32 GB.

The planner counts the overhead (`Docs/model-catalog.md`, "The residency planner"). Before, the estimate
placed by the weights alone and added the overhead after: Nemotron Nano 2 9B at 32 GB was placed resident
(17.8 GB) and refused, and a streamed stage filled the budget with layers and left no room for the
overhead. With the overhead counted, the refused variants went from 271 / 164 / 114 / 54 to
269 / 143 / 88 / 33 of 430. Seventy tier cells turn from refused to fitting; 65 of them stream, among
them Nemotron Nano 2 at 16, 24, and 32 GB and Codestral Mamba at 16 and 24 GB.

A catalog build sets the variant's overhead as `NFKMLXResidencyBudget.loadOverhead`, a task-local value
that every `NFKMLXResidencyBudget.plan` in the factory reads, the build after an unload included. A load
therefore takes the placement its estimate states (`NFKMLXModelBuilderTests`). Under `.automatic`,
`NFKMLXLayerStream.plannedLayers` and MADLAD plan before their resident check when an overhead is set,
DeepSeek counts it before holding its experts stored, and Music 3 takes it at build for the plan it
makes on each run. `NFKMLXHub.backend(for:variant:…)` passes the variant's overhead the same way. A factory
called directly plans with no overhead: it names no variant, and the figure is the variant's default
request's.

Twenty variants took no figure because their reference request exceeded a Mac. Their defaults now run
in pieces, and each model's entry states how and its figure (2026-12-05):
- SwinIR (classical ×2/×3/×4/×8, real-world ×4 M/L, ×4), HAT ×4, HAT-L ×4, Real-HAT-GAN, video
  super-resolution and its clip backend, SD inpaint, and the SD ×4 upscaler split their maps into ordered
  row strips, window rows, or query blocks, each equal to the unsplit forward bit for bit
  (`NFKMLXOrderedBlocksTests`).
- SGMSE+, StoRM, and MP-SENet resample a clip to their 16 kHz, as their reference scripts do. CMGAN cuts a
  long clip into the reference's segments. MP-SENet's and CMGAN's attention, and Resemble Enhance stage 2's
  vocoder, run over ordered pieces.
- Qwen-Image 2.1's image decoder keeps no frame cache and runs its local upper stages over row strips. Its
  request peaks at 24.94 GB with the weights staged, from 33.6 GB. That figure plus the reserve passes the
  32 GB Mac's budget, so the catalog refuses it at every size.

With these figures and the planner counting them, the variants refused at their defaults went from
272 / 146 / 91 / 35 to 288 / 158 / 97 / 37 of 433 at 8 / 16 / 24 / 32 GB. The twenty counted no overhead
before. Every one with a catalog row fits at 32 GB except Qwen-Image 2.1. The lightweight SwinIR releases'
figure fell from 9.37 GB to 4.10 GB. SD 2.1 base takes its family's largest figure, now the SD ×4
upscaler's 14.2 GiB in place of SDXL's 10.6 GiB, so it is refused at 32 GB.

Not measured: the families the store holds only as layer cuts or partial directories (DeepSeek V4, LTX-2,
Mixtral, Qwen2-MoE, Qwen3-MoE, Qwen4-Exp, Sana, Wan 2.2 Animate), releases refused at 32 GB before any
overhead (FLUX.1, LTX-Video, Gemma 4 multimodal E4B), models that build only from a release the store does
not hold (the CLIP and SigLIP probes, EmbeddingGemma, FastSpeech 2, Gemma 3 270M and 1B, Parakeet TDT,
SAM 3 and 3.1, SD 2.1 base, Canary), and HunyuanMT Chimera, whose request needs candidate translations.

## Neural accelerators, and how to measure them

Apple silicon carries matrix units ("NAX" in MLX) from the M5 on. `NFKHardwareProfile` reports
`graphicsGeneration` and `hasNeuralAccelerators`, which are MLX's own gate rather than a reading of
our own, so a claim here and a kernel there cannot disagree. The gate, from
`mlx/backend/metal/device.cpp`: the OS is 26.2 or newer, and the generation parsed from
`MTLDevice.architecture.name` is at least 17, or 18 when the name's last character is `p`, a phone
GPU.

**The parse is positional, not by prefix.** MLX takes the two characters before the last one and
treats a non-digit as zero, so `applegpu_g13s` is 13 and a device name such as `Apple M1 Max` is 0.
Reading "the integer after g" instead would agree on today's names and diverge on a name with a
longer suffix. `graphicsGenerationForArchitecture:` and `architectureHasNeuralAccelerators:` are
class methods taking a name, so the M5 and M6 answers are pinned by tests on hardware that has
neither, and only the performance question is left for the machine.

Measured on the development machine, 2026-09-21, as the baseline an M5 reading sits beside:

| Reading | Apple M1 Max, macOS 26.6.2 |
|---|---|
| `graphicsArchitecture` | `applegpu_g13s` |
| `graphicsGeneration` | 13 |
| `hasNeuralAccelerators` | NO |
| `MTLGPUFamilyApple7` / `Apple8` / `Apple9` | YES / NO / NO |
| `MTLGPUFamilyApple10` / `Apple11` | NO / NO |
| `MTLGPUFamilyMetal4` | YES |

The OS half of the gate already passes here, so on an M5 running this same OS the hardware alone
decides. Which Metal family an M5 reports, and whether `Apple10` or `Apple11` is the one that tracks
the accelerators, is the open question: both read NO here, so this machine cannot answer it.

### The procedure, when an M5 is in hand

1. Read the table above on the M5 and record it beside this one. That alone answers the family
   question and confirms the gate agrees with the hardware.
2. Check what MLX believes. `mlx-c` does not expose `is_nax_available()`, so the reading is indirect:
   set `MLX_METAL_GPU_ARCH=applegpu_g13s` and MLX parses that string instead of the device's, which
   forces its gate to fail on a machine whose hardware passes. A run with the variable and a run
   without it is an A/B on one machine and one build. It is a close proxy rather than a pure toggle:
   the same string also feeds MLX's per-chip buffer limits, so the spoofed run differs in more than
   the accelerators. Say so when recording the numbers.
3. Measure what the pinned core actually accelerates, which is matmul and attention, not everything:
   `steel_matmul` fused and split-K, quantized matmul that is transposed with `K % 64 == 0`, and
   scaled-dot-product attention at any head dimension except 80. A microbenchmark of those three
   needs no weights and no downloads, which is what makes it the first thing to run.
4. Then measure the toolkit's own matmul-bound work: prefill tokens per second on a language model,
   a vision tower forward, one diffusion step, and a restoration model. These are where the
   accelerators pay for a consumer.
5. Check the prediction this sizing model rests on: decode is bandwidth-bound, so `decodeCeiling` and
   `achievedFraction` should mean what they mean today, and decode tokens per second should not move
   with the accelerators. If it does move, the sizing model is wrong about that machine and this file
   is what needs rewriting.
6. Note the OS and the pin. On an OS 27 runtime the NAX gemm and gather kernels are JIT-compiled
   with the system's Metal compiler, and the address-space fix for Metal 4.1 is in mlx core 0.32.1.
   The companion pins a main revision vendoring core 0.32.2, so that fix is present; a tagged
   `mlx-swift` carrying core 0.32 did not exist as of 2026-09-21. Record the mlx core version the
   run used, read from `Source/Cmlx/mlx/mlx/version.h` in the checkout, rather than the mlx-swift
   version, because the two have diverged.

Record the numbers in this file with the chip, the OS build, and the mlx-swift version they were
taken on. A figure without those three is not reproducible.
