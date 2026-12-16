# Looped depth: the published Qwen3.8-27B bridge, interface facts

The clean room's second reading pass (a Fable 5.2 sub-agent, 2026-12-15) documented the checkpoint
`sliderforthewin/Looped-Qwen3.8-27B` (`ckpt_final`, MIT) from the model card, the JSON sidecars, and the
safetensors headers. No tensor data was downloaded. This file holds interface facts (names, shapes,
metadata, forward semantics) and no code. InferKit's loader and forward pass are written from it and from
`looped-depth-features.md`. Hugging Face head at reading: `47c13e122cdb83c5a70acc09186388f1c75d61ca`.

## File

- `ckpt_final.safetensors`: 682 tensors, all F32, 62,853,632 parameters, 251,489,982 bytes. No
  `__metadata__`; the tensors are not stored in name order, so the loader reads the header offsets.
- SHA-256: `0983e9d8c0c44d8d8daa5f0f8213724a33ca6498c5bcc9dd5ee962511b918596` (safetensors),
  `6087606feb6355523134d93e4fa12f9c9a9c3c5a3b498818a82cce525540370b` (`ckpt_final.json`).
- `model-mtp.safetensors` in the same repository is a separate BF16 drafter head, unused by the forward pass.
- Base model `Qwen/Qwen3.8-27B`, snapshot `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. The adapter was
  trained against bfloat16 and is applied unchanged to 8-, 4-, and 1.76-bit builds.

## Sidecar `ckpt_final.json`

Top level: `version` 2, `step` 250, `stage` `v3_stage2_rlvr`, no `T_max`.

`loop_config`:

| Key | Value | Meaning |
|---|---|---|
| `core_start`, `core_end` | 24, 40 | Core layers 24..39; prelude 0..23; coda 40..63 |
| `num_passes` | 4 | The pass count recorded at save; the runtime pass count is free in 1..`max_passes` |
| `max_passes` | 8 | Fixes every offset table at 7 rows |
| `mode` | `gated_workspace` | Entry gate plus mixers |
| `entry_rank`, `mixer_rank` | 128, 128 | Low-rank widths |
| `lora_rank`, `lora_alpha` | 16, 32.0 | LoRA scale alpha / rank = 2.0, core and coda |
| `lora_targets` | `routing_and_out` | The target set below |
| `coda_lora_rank`, `coda_lora_layers` | 16, 12 | Coda LoRA on layers 40..51 |
| `per_pass_conditioning` | true | Offset tables present |
| `fp32_lora_eval` | false | LoRA runs in the activation type at inference |

Absent keys take these defaults: `delta_rms_match` false (no tanh on `g_mix`, `gamma`, `delta_kappa`; deltas
not RMS-matched), `loop_cd_omega` 0, `loop_cd_ref` `prev`, `loop_cd_rms_match` true, no `t_max` cap.

A sidecar with `version` below 2 or missing defaults to `lora_targets` `out_only`, no pass conditioning,
LoRA scale 1, and float32 LoRA. A version 1 key ending `.mixer.kappa` becomes `.mixer.delta_kappa` with 1
subtracted. `ckpt_final` needs no renaming.

## Tensors

H = 5120. `c` is the core step 0..15 (layer 24 + c); `k` is the coda step 0..11 (layer 40 + k). A layer is
full attention where (index + 1) mod 4 = 0: core steps 3, 7, 11, 15 and coda steps 3, 7, 11. Low-rank maps
are stored `(rank, input)` for the down map and `(output, rank)` for the up map.

**Entry gate** (10), prefix `workspace_entry.`:

| Name | Shape |
|---|---|
| `norm_s.weight`, `norm_a.weight` | (5120) |
| `entry_a` | (128, 10240); input columns 0..5119 take the normed state, 5120..10239 the normed anchor |
| `entry_b` | (5120, 128) |
| `g_state_base`, `g_mix_base` | (5120) |
| `g_state_pass`, `g_state_rem`, `g_mix_pass`, `g_mix_rem` | (7, 5120) |

**Mixers** (144), `core_steps.<c>.mixer.<leaf>` for every c:

| Leaf | Shape |
|---|---|
| `norm.weight` | (5120) |
| `mix_a` | (128, 5120) |
| `mix_b` | (5120, 128) |
| `gamma`, `delta_kappa` | (5120) |
| `gamma_pass`, `gamma_rem`, `dkappa_pass`, `dkappa_rem` | (7, 5120) |

**Core LoRA** (384), `core_steps.<c>.layer.<module>.<proj>.{lora_a (16, in), lora_b (out, 16),
pass_delta (7, 16), rem_delta (7, 16)}`:

| Module.proj | Steps | in → out |
|---|---|---|
| `linear_attn.in_proj_qkv` | linear | 5120 → 10240 |
| `linear_attn.in_proj_b`, `linear_attn.in_proj_a` | linear | 5120 → 48 |
| `linear_attn.out_proj` | linear | 6144 → 5120 |
| `self_attn.q_proj` | full | 5120 → 12288 |
| `self_attn.k_proj`, `self_attn.v_proj` | full | 5120 → 1024 |
| `self_attn.o_proj` | full | 6144 → 5120 |
| `mlp.up_proj` | all | 5120 → 17408 |
| `mlp.down_proj` | all | 17408 → 5120 |

`mlp.gate_proj` is not adapted.

**Coda LoRA** (144), `coda.<k>.<module>.<proj>.{lora_a, lora_b}`: the same targets and shapes, no
`.layer.` segment, no pass tables.

## Forward semantics (version 2, `delta_rms_match` false)

- **Passes.** The prelude runs once; its output is the anchor `a`. Pass 0 runs the stock core (no entry, no
  mixers, no core LoRA) to `m₀`. Pass p ≥ 1 starts from `Entry(a, m_{p−1})`; before each core step c the
  input becomes `Mixer_c(x, m_{p−1})`, and the layer runs with core LoRA on. Every mixer of pass p reads the
  previous pass's core output `m_{p−1}`. The coda runs once on `m_{T−1}` (or its extrapolation), with coda
  LoRA on only where T > 1, then the stock final norm and head. At T = 1 no adapter tensor is read.
- **Slots.** Pass p of T reads pass slot p − 1 and remaining slot T − 1 − p, each clamped to 0..6 (and to
  `T_max` − 2 where a sidecar carries `T_max`). An effective vector is `base + pass[pass slot] +
  rem[remaining slot]`, the same slots for the entry, every mixer, and every core LoRA of that pass.
- **Entry**, float32 throughout, cast to the anchor's type at the end:
  - `n_s = RMSNorm(s; norm_s.weight)`, `n_a = RMSNorm(a; norm_a.weight)`: ε 1e-5 inside the root, mean over
    the hidden dimension, learned weight, no bias.
  - `ŝ = n_s · √(mean(a²) + 1e-6) / √(mean(n_s²) + 1e-6)`, per token.
  - `δ = entry_b · (entry_a · [n_s ; n_a])`, state first.
  - `x = a + tanh(g_state) ⊙ (ŝ − a) + g_mix ⊙ δ`.
- **Mixer**, float32, cast back: `u = RMSNorm(m_prev; norm.weight)` (ε 1e-5), `δ = mix_b · (mix_a · u)`,
  `x + delta_kappa ⊙ x + gamma ⊙ δ`. The layer's own input norm then reads the mixed stream.
- **LoRA.** `y = W x + 2.0 · B (g ⊙ (A x))`. Core: `g = 1 + pass_delta[pass slot] + rem_delta[remaining slot]`
  in rank space. Coda: `g = 1`. The Python reference computes A x in the activation type and folds the
  scale in float32; the serving runtimes fold `scale · g` into B in float32 and cast A and B to bfloat16.
  Bit parity holds against one of the two only.
- **Extrapolation (LoopCD).** At T ≥ 2 and ω ≠ 0: `h = m_{T−1} + ω (m_{T−1} − m_ref)` in float32, `m_ref =
  m_{T−2}` (`prev`) or `m₀` (`first`), rescaled per token to the RMS of `m_{T−1}` (ε 1e-6). The library
  default is ω = 0; the serving runtimes use ω = 0.15 at T ≥ 3 with `prev`.
- **Cache.** Per pass: 24 prelude slots, T × 16 core slots, 24 coda slots. Each pass keeps its own KV and
  linear-attention state, attends only to its own pass's earlier tokens, and sees the same positions. This
  is InferKit's ``NFKMLXLoopCacheMode/perLoop``; last-loop caching is an InferKit option this adapter was
  not trained with, measured before it is recommended.
- **Defaults of the reference runtimes:** T = 3 and the `v3.1/ckpt_200` adapter (same names and shapes,
  `T_max` 4).

## Verification

1. Structure: 682 tensors, 62,853,632 parameters, the per-group counts, the SHA-256.
2. T = 1 with the adapter loaded equals the stock logits exactly.
3. Zeroed effective gates and LoRA off give the T = 1 logits at any T.
4. Gate diagnostics computable from the tensors: mean and max |tanh(g_state_eff)| at slots (0, 0), mean
   |g_mix_eff|, the mixers' mean |gamma_eff|, the mean RMS of the `lora_b` tensors. No published values.
5. Greedy agreement with the Python reference at T = 2 and 3, to bfloat16 rounding.

## The Qwen4-35B-A3B bridge is a different format

`sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best`): `__metadata__` `{"format": "looped-qwen4-exp-v1"}`, 46
F32 tensors, 12.8M parameters, no LoRA, sparse mixers `cross_pass_mixers.<L>` at layers 15, 19, 23, 27,
four-stream gates (4, 2048), per-stream norms and RMS matching at ε 1e-6, RMS-matched deltas with tanh on
every gate, extrapolation reference `first`. Its loader is separate.
