# Looped depth: clean-room features of `jasontitus/loopedqwen`

This file is the concept specification from the clean room's reading side. A sub-agent (Fable 5.2,
2026-12-15) read the public repository `jasontitus/loopedqwen` at HEAD `24e130a` (2026-12-09) and
wrote down its features as concepts, parameters, formulas, and reported measurements. It carries no
code. The InferKit implementation is built from this file and from `looped-depth.md`, never from the
repository's source. Provenance: MIT-licensed repository; the published adapters
`sliderforthewin/Looped-Qwen3.8-27B` and `sliderforthewin/Looped-Qwen4-35B-A3B` are MIT as well.

Each feature is classified:

- **GENERIC**: one sensible way exists; any implementation looks the same.
- **SPECIFIC**: a design choice among alternatives. The alternatives and the better one are named, so
  InferKit upgrades rather than copies.

## Summary

- The project adds recurrent depth to a frozen, pretrained decoder. A contiguous middle block of
  layers (the **core**) runs T times per token. The layers before it (the **prelude**) and after it
  (the **coda**) run once. A small trained adapter carries state between passes.
- It is **not training-free**. The adapter is trained with supervised fine-tuning and then
  reinforcement learning with verifiable rewards. The depth T and an inference-time extrapolation
  (LoopCD) are the only runtime settings. A zero-initialized adapter reproduces the base logits at
  every T.
- The headline claim is token compression: the looped Qwen3.8-27B reaches similar accuracy with
  about half the visible reasoning tokens. The repository makes no "4B beats 27B" claim; that claim
  belongs to NVIDIA's natively looped Dory 1.0 4B (see `looped-depth.md`).
- Base models: `Qwen/Qwen3.8-27B` (primary, 64 layers, hidden 5120), MLX 4/6/8-bit packs and a
  1.76-bit pack of it, `Qwen/Qwen4-35B-A3B` (40-layer MoE, trained and evaluated), and
  `Qwen/Qwen3.8-Flash-Next` (48-layer MoE, untrained infrastructure only).
- Papers it cites: "Decoding Looped Transformers Better for (Almost) Free" (arXiv:2610.02185,
  LoopCD), "Looped Models are Fast Multi-Token Predictors" (arXiv:2611.33896), "Self-Distilled
  Reasoner" (arXiv:2601.18734), "Language Models Can Rewrite Their Own Weights" (arXiv:2611.21885).

## Features

### F1. Three-segment recurrent depth (prelude, core × T, coda). SPECIFIC

- Embed, run the prelude once, the core T times, the coda once, then the final norm and head.
  Effective depth is N + (T−1)·|core|.
- `core_start` (default 24) and `core_end` (default 40, exclusive), with 0 < start < end < N. Both
  are multiples of the architecture's layer-pattern period (4 on Qwen3.8: three Gated DeltaNet layers
  then one full-attention layer).
- `num_passes` T: 1 to `max_passes` (default 8). Shipped default 3.
- Geometries: Qwen3.8-27B 0–23 / 24–39 / 40–63; Qwen4-35B-A3B 0–11 / 12–27 / 28–39; Flash-Next
  0–15 / 16–31 / 32–47. The core is the middle quarter in every case.
- The loop runs for every token, in prefill and decode, inside and outside thinking.
- Upgrade: the repository never sweeps the range. InferKit makes the range configurable and measures
  at least two ranges and two core sizes. Alignment to the architecture's repeating unit is kept.

### F2. Exact identity at T=1. SPECIFIC, kept

- Pass 0 of the core runs the unmodified base with adapters off. Coda adapters engage only when
  T > 1. T=1 is bit-identical to the stock model for any trained adapter.
- It gives a free control arm and a safe fallback.

### F3. Entry gate between passes. SPECIFIC

- Inputs: the anchor A (the prelude output, reused every pass) and the previous pass's core output s.
- The input to pass p ≥ 1 is x = A + tanh(g_state) ⊙ (ŝ − A) + g_mix ⊙ Δ, where ŝ is s RMS-normalized
  and rescaled to A's per-token RMS, Δ is a low-rank projection (rank 128) of [norm(s), norm(A)], and
  g_state and g_mix are per-channel vectors initialized to zero. Gate math runs in float32.
- The low-rank output matrix starts small and non-zero, so the gates receive gradient at step 0
  while the output is still exactly A.
- Other modes: `anchor_reset` (each pass restarts from A) and `residual_refine` (each pass starts
  from the previous output with a zero-init gated interpolation).
- A rank-64 reset design collapsed to a fixed point at T ≥ 3; full-width interpolation fixed it.
  Anchor grounding with RMS matching kept the untrained T=5 stable.

### F4. Per-layer cross-pass mixer. SPECIFIC

- Before each core layer on passes ≥ 1: x + δκ ⊙ x + γ ⊙ LowRank(norm(m_prev)), where m_prev is the
  previous pass's core-exit state, rank 128, and γ and δκ are zero-init per-channel vectors.
- `mixer_layers` restricts mixers to a subset; the Qwen4-35B release uses only the four
  attention-layer boundaries. `mixer_source` is `core_exit` or `layer_tap`.
- Upgrade: the sparse four-mixer variant with no LoRA (12.8M parameters) still measured a held-out
  gain. Start sparse and add mixers only when measured.

### F5. Pass-conditioned LoRA on the core, plain LoRA on the early coda. SPECIFIC

- Targets: attention q/k/v/o, the linear-attention input and output projections, and the MLP up and
  down projections. Rank 16, alpha 32. Coda LoRA on the first 12 coda layers only.
- Core LoRA is active on passes ≥ 1 only; coda LoRA only when T > 1. MoE variants freeze routed
  experts and adapt the shared expert and the router.
- 62.9M trainable parameters on the 27B (240 MB in float32).
- Upgrade: the repository's own later evidence argues against LoRA as a default. LoRA lets training
  bypass the loop (the inter-pass gate stayed 1.5% open), confounds attribution, and regresses easy
  prompts. The zero-LoRA variant opened the gates 13× wider. InferKit trains the bridge alone first
  and adds LoRA as an explicit second phase.

### F6. Pass-index conditioning. SPECIFIC

- Each gate and LoRA scale has a base value plus two zero-init offset tables, one indexed by pass
  index and one by passes remaining. Depths beyond the trained maximum reuse the deepest slot.
- Upgrade: the repository proposes and never builds a smooth basis in normalized progress
  τ = (p−1)/max(1, T−2) with features [1, τ, 1−τ, τ(1−τ)]. Every basis gets gradient at every depth,
  so it extrapolates T better. InferKit uses the smooth basis.

### F7. Per-pass cache layout. GENERIC for per-pass caching

- Cache slots = |prelude| + T·|core| + |coda|. Each core pass keeps its own KV cache and its own
  linear-attention state; pass p attends to pass-p keys of earlier tokens.
- Every pass sees the same token positions. No per-pass position offset.
- A cache built for one T is rejected for another. Base weights are shared across passes.
- Upgrade: NVIDIA's Dory offers **last-loop caching**, one cache per layer holding the final pass's
  keys, so memory stays at one-pass size at any T. The repository lacks it. InferKit offers both.

### F8. LoopCD-Hidden: contrastive extrapolation. SPECIFIC

- Before the coda, the final core state becomes h = rms_match(m_final + ω·(m_final − m_ref), m_final),
  computed in float32. No extra passes and no extra cache.
- `loop_cd_omega` (0 by default; 0.15 at T ≥ 3, 0.20–0.25 at T=2 in shipped settings), `loop_cd_ref`
  (`prev`, the pass T−2 state, or `first`, the pass 0 state), `loop_cd_rms_match` (default true).
- Off during training, at T=1, and at ω=0.
- Evidence is mixed: +3.2 pp pooled at T=3 (314 items), neutral at T=2, slightly worse in the
  controlled Qwen4 run, and the main lever at 4-bit (+11 pp on 18 items). InferKit ships it off by
  default with ω tuned per model.

### F9. Thinking-phase gating of LoopCD. SPECIFIC

- ω is forced to 0 outside thinking: a request flag, an explicit per-token mask, or per-token
  detection of the thinking span by token id.
- Extrapolation hurt greedy direct-answer suites (77.4% vs 80.5% on HumanEval+ Direct).
- Upgrade: InferKit already tracks the reasoning span in its generation loop
  (`NFKMLXReasoningFormat`), so the gate reads that state instead of re-detecting token ids.

### F10. Runtime depth selection. GENERIC

- One loaded model serves any T from 1 to the maximum, chosen per launch or per request.
- Repository guidance: T=3 with LoopCD by default; T=2 without LoopCD for tight memory or direct
  answers; T=1 for exhaustive long-budget reasoning (GPQA-style). Weakly supported (see Evaluation).

### F11. Ablation and control modes. SPECIFIC, kept

- `control_t1`: one pass with the adapters on and the bridge bypassed, which separates the adapter's
  effect from the recurrence. Also `ablate_adapters`, `anchor_only`, `force_carry`, and gate
  diagnostics (mean and max gate openness, LoRA RMS).
- InferKit ships the d=1 control. It is the only way to tell loop gains from adapter gains.

### F12. RMS-matched deltas ("open channel"). SPECIFIC, preferred

- The low-rank deltas of the entry gate and mixers are rescaled to the per-token RMS of the stream
  they join (stop-gradient on the reference). g_mix, γ, and δκ pass through tanh. Low-rank output
  matrices start at 1/√rank.
- Measured: mean gate openness rose from 1.5% to about 9%; held-out loss fell 14% in 150 steps with
  no LoRA.

### F13. Supervised training recipe. SPECIFIC

- T is sampled per step from {2, 3, 4}.
- Losses: cross-entropy on the final pass, or deep supervision weighted ∝ p²; a sparse top-128 KL to
  the frozen T=1 teacher over a tail window (λ 0.1–0.2); KL-only retention steps (25%); a hinge that
  makes the looped loss beat the same adapter's single pass by a margin; a hinge that makes loss at T
  beat loss at T−1; an optional multi-token-prediction auxiliary loss.
- Anti-shortcut devices: train the bridge alone for the first 150 steps; drop the anchor 25% of the
  time; elide 20% of intermediate reasoning clauses on T ≥ 3 steps; select checkpoints only on a
  positive held-out loop gain.
- Optimizer: AdamW, no decay on gates and norms, a dedicated higher learning rate for g_state, the
  mixer γ scaled by 1/√(mixer count). Cosine schedule, 15% warmup, 10% floor.
- Scale: 150–1,200 steps at sequence lengths 320 to 4k.
- The KL-to-T=1 anchor, the bridge-first phase, and the two hinges produced measurable recurrence.
  A stop-token penalty and brevity rewards were net harmful.

### F14. Reinforcement learning stage. SPECIFIC, optional

- Group rollouts at T=2 and T=3 with sandboxed test rewards, a bonus when looping succeeds where T=1
  fails, a clean-stop bonus, and a clipped sequence-level policy-ratio objective with a KL anchor.

### F15. Multi-token-prediction drafting under looping. SPECIFIC

- The base's native one-layer MTP head is recalibrated to the looped coda output and verifies
  losslessly with deferred commit. Measured on an M5 Max: 37.1 / 36.7 / 29.6 tok/s at T=1/2/3 with
  MTP against 16.8 / 11.0 / 9.2 without.
- Applies only to bases that ship an MTP head.

### F16. External drafter taps. SPECIFIC, peripheral

- Hidden states exposed at fixed layers for an external block drafter, taken from the last pass for
  core layers.

### F17. Stability guards. SPECIFIC, unmeasured

- Outlier-preserving LoopCD (channels above k × the token RMS left untouched).
- A step damper for interior passes: cap ‖step‖ at ρ·‖previous step‖ with ρ < 0.618.
- Adaptive halting: stop when passes ≥ 2, the relative step < 0.25, cosine(previous, current) ≥ 0.85,
  and no recent burst. Not wired into serving; no results reported.
- Per-token halting conflicts with per-pass caches (a skipped pass leaves a hole). Last-loop caching
  removes that conflict, which is an InferKit upgrade.

### F18. Low-bit behavior. SPECIFIC

- The bf16-trained adapter applies unchanged to 8-, 4-, and 1.76-bit packs.
- Proposed, not measured: hold the core at a higher precision than the rest, since its error
  compounds over passes. This maps onto InferKit's precision ladder.

### F19. Windowed depth ("fast/slow"). SPECIFIC

- T=3 for the first N thinking tokens (2,048 or 4,096), then T=1. A request-level planner skips the
  loop for non-thinking or low-entropy requests.
- Measured on Qwen4-35B-A3B: 81.50% macro against 81.37% for full T=3, at 36.6% less wall-clock.
- The repository switches depth by re-prefilling the text at the new depth.
- Upgrade: with last-loop caching the depth changes in place per token, with no re-prefill.

### F20. Shallow drafting with deep verification. SPECIFIC, unmeasured

- A shallow pass drafts K tokens; the full-depth model verifies. Protocol only; no speedup measured.

### F21. MoE and multi-stream residuals. SPECIFIC to those architectures

- Per-stream normalization for hyper-connection residual streams; an n-gram embedding stays in the
  prelude so it runs once; the sparse-attention cache and indexer are per pass.

### F22. Serving and tooling. GENERIC plumbing

- Loader plugins for other servers, adapter hot-swap, pack exporters, an OpenAI-compatible server
  with `--depth` and `--think-cap`, and a contamination auditor. InferKit's own serving covers this.

## Evaluation (as reported)

- Mature protocol: thinking suites at temperature 1.0, top-p 0.95, top-k 20; direct suites greedy;
  per-item paired seeds; caps of 24k to 80k tokens. Suites: LiveCodeBench v6, AIME 2024/2025,
  GPQA Diamond, MMLU-Pro, HumanEval+, MBPP+, HumanEvalFix, BFCL.
- Qwen3.8-27B (single seed): LiveCodeBench 72.6% → 78.9% at T=3 with half the tokens; AIME 2024
  93.3% → 96.7%; MMLU-Pro 82.2% → 83.2% at a third of the tokens; GPQA Diamond 86.9% → 82.3% (a
  loss); HumanEvalFix 98.8% → 93–97% (a loss). Thinking tokens fall 49–73%.
- Loop against adapter: the same weights with the bridge on against off, +3.5 pp macro over 648
  problems; against a matched T=1 LoRA, +2.1 pp.
- Qwen4-35B-A3B controlled rerun (3 seeds, forced thinking budget, 861 rollouts per arm): T=3 82.57%
  against stock 81.98%, p = 0.795, statistical parity. T=3 beats T=2 (p = 0.033). Thinking tokens fall
  46–49% on agentic and bug-repair suites.
- Assessment: the token-compression effect and the T=1 identity are robust. The accuracy gains on
  the 27B are single-seed and selected on the same suites; the one multi-seed study found parity.

## Costs and failure modes (as reported)

- Per-token layer visits scale as (N + (T−1)·|core|)/N: 1.25×, 1.5×, 1.75× at T = 2, 3, 4 on the 27B.
- Mac single stream without MTP: 16.8 / 11.0 / 9.2 tok/s at T = 1, 2, 3. End-to-end time drops only
  where thinking tokens shrink.
- Each extra pass adds about 16 KB of bf16 KV per token on the 27B. Measured 8-bit peaks: 32.9 /
  34.0 / 35.7 / 36–37 GB at T = 1–4. A 4-bit looped pack failed to fit a 24 GB Mac.
- Failure modes: fixed-point collapse with a low-rank reset entry; reasoning suppressed without
  chain-of-thought retention; premature end of thinking on long budgets; cap truncation from a stop
  penalty; a plateau past the trained depth; collapse at T=4 on the 1.76-bit pack; LoopCD hurting
  greedy non-thinking output.

## Generality (the sub-agent's assessment)

- The entry gate, mixers, pass conditioning, per-pass caches, LoopCD, and the T=1 identity apply to
  any pre-norm decoder with a residual stream. Qwen3.8 specifics are the 4-layer period, the
  linear-attention state per pass, the MTP head, and the LoRA target names.
- Vision-language models: transfers to the language tower directly; untested.
- Diffusion transformers: expressible, with no evidence, and the benefit (fewer visible reasoning
  tokens) has no analogue; the step count already spends test-time compute. Low priority.
- Speech decoders: autoregressive codec decoders are structurally compatible; no evidence.
- The binding constraint is training: each base needs its own adapter.

## Open questions

1. Whether a training-free mode (plain repetition, zero gates) is worth shipping. The repository
   never evaluates it untrained.
2. The core range per model, which the repository never sweeps.
3. Bridge-only or bridge plus LoRA as the default.
4. Unscaled against RMS-matched deltas, which changes checkpoint compatibility.
5. Whether to load the published adapters. That needs a second reading-side pass for the tensor
   layout and metadata keys, which this file omits.
6. Depth changes within a sequence.
7. Prompt-cache keys must carry T, the adapter identity, and the LoopCD settings.
8. The LoopCD default and its thinking gate.
9. The evaluation bar: at least 3 seeds, a forced thinking budget, the d=1 control, a low-effort
   stock control, and paired sign tests.
10. Whether the core needs a higher precision under quantization.
11. Catalog memory facts need a per-pass cache term and a depth-against-context guard.
