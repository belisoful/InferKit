# Open-model porting candidates

A survey of open-weight models from large vendors (NVIDIA, Meta, Microsoft, Intel, Mistral, IBM,
Stability AI, Black Forest Labs, Tencent, ByteDance, Kyutai, Apple, Amazon, Google) that InferKit does
not yet support, scored as candidates for future MLX ports. This is preliminary research. Nothing here
is committed, and no port is scheduled by its presence on this list.

Surveyed on 2026-09-05. Every row was checked against the vendor page, the Hugging Face card, or the
official repository for license and reference-implementation availability at that date. The model
landscape moves faster than a release, so re-verify a candidate's license and reference before starting
it. This document complements the [Roadmap](inference-guide.md#roadmap), which tracks the standout pick
per modality that is already scoped; the entries here are the wider field the roadmap draws from.

## Contents

- [How to read this](#how-to-read-this)
- [The architectural lens](#the-architectural-lens)
- [Tier 1 — clean near-term wins (SHIPPED)](#tier-1--clean-near-term-wins-shipped)
- [Tier 2 — strong, mostly permissive (SHIPPED)](#tier-2--strong-mostly-permissive-shipped)
- [Tier 3 — strategic frontier, high cost](#tier-3--strategic-frontier-high-cost)
- [Updates to shipped families (Tiers A–C)](#updates-to-shipped-families-tiers-ac)
- [Text-to-speech candidates](#text-to-speech-candidates)
- [Speech recognition, speech-to-speech, and enhancement candidates](#speech-recognition-speech-to-speech-and-enhancement-candidates)
- [3D asset generation candidates](#3d-asset-generation-candidates)
- [Novel but license-blocked](#novel-but-license-blocked)
- [Vendor verdicts](#vendor-verdicts)
- [Connections to existing work](#connections-to-existing-work)
- [Recommendation](#recommendation)

## How to read this

A candidate is scored on four axes:

- **Novelty** — distance from an architecture InferKit already ports. A model that reduces to a covered
  decoder or encoder scores low, whatever its headline capability.
- **License** — whether the weights are redistributable and commercially usable. Code license and weight
  license differ often. The toolkit is license agnostic: it downloads nothing it redistributes, and
  compliance with a weight license is the consumer's. A restrictive license lowers a candidate's
  priority and never blocks its port; the entry records the license so the consumer can read it.
- **Reference** — whether a third-party implementation exists to measure parity against. The toolkit
  ports at exact reference parity, so a runnable oracle (HF `transformers`, HF `diffusers`, or the
  official repository) is a prerequisite, not a nicety.
- **Effort** — rough port difficulty, including new operations, model size against a 32 GB machine, and
  reference availability on the CPU rather than CUDA only.

Priority favors a candidate that is novel, permissively licensed, backed by a runnable reference, and
tractable in size, in that combination.

## The architectural lens

Most "new" LLMs and VLMs from these vendors reduce to a decoder or encoder InferKit already runs, so
vendor is the wrong axis. The useful question is which architecture *families* the toolkit lacks. The
territory that is genuinely new:

- **State-space models (Mamba-2 / selective scan).** No state-space layer exists in the toolkit. One
  selective-scan implementation unlocks a whole class of recent LLMs.
- **Time-series forecasting.** A new modality, built on the T5 encoder-decoder already at parity.
- **MMDiT (multimodal joint-stream diffusion).** Flux and Stable Diffusion 3 run text and image tokens
  through joint attention, distinct from the covered SD UNet and the LTX/Wan/SANA/Z-Image single-stream
  DiTs.
- **Generative detection and OCR through location tokens.** Florence-2 emits coordinates and polygons as
  text tokens from a seq2seq decoder.
- **Transformer-in-codec.** Mimi interleaves transformer layers into a convolutional codec, distinct
  from the convolutional DAC and SNAC.
- **JEPA video encoders, point tracking, and 3D-asset diffusion.** Tasks with no covered analog.

## Tier 1 — clean near-term wins (SHIPPED)

Novel enough to be worth porting, permissively licensed, backed by a runnable reference, and tractable
in size. Every row has shipped.

| Model | Vendor | Task | Architecture | License | Reference | Effort |
|-------|--------|------|--------------|---------|-----------|--------|
| **BigVGAN v2** — SHIPPED (`NFKMLXBigVGAN`) | NVIDIA | Vocoder | GAN generator with Snake anti-aliased periodic activations and low-pass filtered resampling | MIT | `NVIDIA/BigVGAN` + HF `transformers` | Low–Med |
| **Mimi** — SHIPPED (`NFKMLXMimi`) | Kyutai | Neural codec | SEANet conv encoder/decoder with interleaved transformer layers and split RVQ (one semantic codebook plus acoustic) | Code MIT, weights CC-BY-4.0 | `kyutai-labs/moshi` (PyTorch and MLX) + HF `MimiModel` | Low–Med |
| **Chronos-Bolt** — SHIPPED (`NFKMLXChronos`, Swift API) | Amazon | Time-series forecasting | T5 encoder-decoder over patched observations, direct multi-step quantile forecast | Apache-2.0 | `amazon-science/chronos-forecasting` + HF | Low–Med |
| **Pixtral vision tower** — SHIPPED (`NFKMLXPixtral`) | Mistral | Vision-language | From-scratch variable-resolution ViT with 2D RoPE, feeding a Mistral decoder | Apache-2.0 | HF `transformers` (`PixtralVisionModel`) | Med |
| **Flux.1 [schnell]** — SHIPPED (`NFKMLXFluxPipeline`) | Black Forest Labs | Text-to-image | Hybrid MMDiT, roughly 19 double-stream plus 38 single-stream blocks, rectified flow | Apache-2.0 | HF `diffusers` (`FluxPipeline`) | High |

Notes:

- **BigVGAN v2** adds a real vocoder architecture over the HiFi-GAN and iSTFTNet vocoders already
  shipped, and loads through the existing weight-norm-fusion pattern. An optional fused CUDA kernel
  exists, and the default reference is pure PyTorch.
- **Mimi** carries a transformer core and semantic vector quantization that DAC and SNAC do not, and it
  is the one codec here with an official MLX reference (`moshi-swift`) to cross-check against. The RVQ
  machinery from the DAC and SNAC ports transfers.
- **Chronos-Bolt** opens a new modality at low architectural cost, because it is a patched T5 and the
  toolkit already ships a parity-verified T5 and umT5.
- **Pixtral** contributes a novel vision tower; the decoder half reuses the covered dense Mistral stack.
- **Flux.1 [schnell]** completes a generation family InferKit half-owns: the Flux VAE is already ported,
  and schnell is the Apache-2.0 member of the Flux family.

## Tier 2 — strong, mostly permissive (SHIPPED)

Strong models, most of them permissively licensed. The two Stability AI releases carry the Stability AI
Community License. Every row has shipped.

| Model | Vendor | Task | Architecture | License | Reference | Effort |
|-------|--------|------|--------------|---------|-----------|--------|
| **Florence-2** — SHIPPED (`NFKMLXFlorence2`) | Microsoft | Unified vision: caption, detect, ground, segment, OCR | DaViT dual (spatial + channel) attention encoder → BART-style seq2seq emitting location tokens | MIT | HF `transformers` (`Florence2`) | High |
| **Voxtral-Mini 3B** — SHIPPED (`NFKMLXVoxtral`) | Mistral | ASR and speech translation | Whisper large-v3 encoder (reused) → 2-linear projector → Llama decoder (reused); tekken tokenizer | Apache-2.0 | HF `transformers` (`VoxtralForConditionalGeneration`) | Med |
| **Granite Speech 3.3-2B** — SHIPPED (`NFKMLXGraniteSpeech`) | IBM | ASR and translation | Conformer encoder and window Q-former projector → dense Granite decoder, audio LoRA folded | Apache-2.0 | HF `transformers` (`GraniteSpeechForConditionalGeneration`) | Med |
| **Canary-1B-v2** — SHIPPED (`NFKMLXCanary`) | NVIDIA | ASR and speech translation | biased FastConformer encoder (reused from Parakeet) → Transformer attention encoder-decoder; Metaspace BPE tokenizer | CC-BY-4.0 | NeMo (`EncDecMultiTaskModel`) | Med |
| **V-JEPA 2** — SHIPPED (`NFKMLXVJEPA2`) | Meta | Video and image encoder | ViT trained by joint-embedding predictive masked-latent prediction; inference is a ViT forward | MIT weights | HF `transformers` + `facebookresearch/vjepa2` | Med |
| **Wav2Vec2 / Wav2Vec2-BERT / HuBERT** — SHIPPED (`NFKMLXWav2Vec2`, `NFKMLXWav2Vec2Bert`) | Meta | Speech SSL and CTC ASR | Conv feature extractor + transformer encoder + CTC head | Apache-2.0 (base checkpoints) | HF `transformers` | Low–Med |
| **TrOCR** — SHIPPED (`NFKMLXTrOCR`) | Microsoft | OCR | ViT/BEiT encoder + RoBERTa decoder, standard seq2seq | MIT | HF `transformers` (`VisionEncoderDecoder`) | Low–Med |
| **Table Transformer (TATR)** — SHIPPED (`NFKMLXTableTransformer`) | Microsoft | Table detection and structure | Vanilla DETR, ResNet-18 backbone, no deformable attention | MIT | HF `transformers` + official repo | Low–Med |
| **TimesFM 2.5** — SHIPPED (`NFKMLXTimesFM`) | Google | Time-series forecasting | Decoder-only over non-overlapping patches, single-pass horizon, 9-quantile head | Apache-2.0 (2.5 only) | HF + `google-research/timesfm` | Med |
| **Cosmos Tokenizer** — SHIPPED (`NFKMLXCosmosTokenizer`) | NVIDIA | Image and video tokenizer | Haar wavelet patcher → 2D (image) or factorized causal 3D (video) autoencoder; continuous latents or FSQ tokens; all ten 0.1 releases | Code Apache-2.0, weights NVIDIA Open Model License | `nvidia-cosmos/cosmos-predict1` tokenizer modules + HF | Med |
| **Sa2VA** — SHIPPED (`NFKMLXSa2VA`) | ByteDance | Segmentation VLM | SAM 2 and a LLaVA-style VLM fused in a shared token space | Apache-2.0 as stated; four releases carry a Qwen Research, SAM, or Llama 2 component (`Docs/companions.md`) | `bytedance/Sa2VA` + HF | Med |
| **SD 3.5 Large/Medium/Large Turbo** — SHIPPED (`NFKMLXSD3Generator`); medium at release parity, large and turbo measured on four-block cuts | Stability AI | Text-to-image | MMDiT-X with QK-norm and dual attention, three text encoders (2×CLIP + T5) | Stability Community (free under $1M revenue) | HF `diffusers` (`SD3Transformer2DModel`) | Med–High |
| **Stable Audio Open 1.0** — SHIPPED (`NFKMLXStableAudioGenerator`) | Stability AI | Text-to-audio | Latent audio DiT over an Oobleck autoencoder, T5 conditioning | Stability Community | HF `diffusers` (`StableAudioPipeline`) | Med–High |

Notes:

- **Florence-2 is now shipped at reference parity** (`NFKMLXFlorence2`, base and large). It performs
  captioning, detection, and grounding through one seq2seq decoder that emits `<loc_0..999>` location
  tokens. The DaViT vision tower pairs windowed spatial attention with grouped channel attention in
  every block, a dual-attention form new to the toolkit.
- **Granite Speech 3.3-2B is now shipped at reference parity** (`NFKMLXGraniteSpeech`): a Conformer
  acoustic encoder and a BLIP-2 Q-former projector feed a dense Granite decoder, with the released audio
  LoRA adapter folded in; the released 2b matches by shape across all 937 base tensors, the encoder /
  projector / logit cosines are ~1.0, and the backend transcribes the validation clip exactly. Its
  decoder is the dense `granite` (Llama + Granite's four multipliers), not the 4.0-H hybrid.
  **Voxtral-Mini** decomposes into a Whisper-family encoder (shipped) and a Mistral decoder the toolkit
  already runs, so the work is mostly wiring. The 24B Voxtral and 8B Granite Speech are too large for the
  target machine; the 3B and 2B variants fit.
- **Canary-1B-v2** reuses the FastConformer encoder from the Parakeet port; the attention
  encoder-decoder decoder is the new work. Canary-Qwen uses a Qwen decoder already covered, so it is a
  lower priority.
- **TrOCR and Table Transformer are now shipped at reference parity** (`NFKMLXTrOCR`,
  `NFKMLXTableTransformer`). TrOCR reads a handwritten line through a ViT encoder and a BART-style
  decoder. Table Transformer is a vanilla DETR over a ResNet-18 backbone.
- **V-JEPA 2 and Sa2VA are now shipped at reference parity** (`NFKMLXVJEPA2`, `NFKMLXSa2VA`). V-JEPA 2
  is a video ViT-L with a 3D tubelet embedding and 3D rotary position. Sa2VA-4B joins an InternViT
  encoder and a Qwen2.5-3B decoder to the shipped SAM 2 network, which draws a mask for each `[SEG]`
  token the decoder emits.
- **TimesFM 2.5** is a second time-series family. Stay at 2.5 or earlier; TimesFM 3.0 carries a
  non-commercial license.
- **Cosmos Tokenizer is now shipped at reference parity** (`NFKMLXCosmosTokenizer`): all ten released
  image and video tokenizers load from their own TorchScript `autoencoder.jit`, and the post-training
  objective ships with them. It shares no code with the LTX and Wan VAEs: its causal convolutions are
  factorized into spatial and temporal kernels and its resampling blocks add a strided convolution to
  an average pool. The code is Apache-2.0 and the weights use the commercially usable NVIDIA Open
  Model License.
- **Stable Audio Open 1.0 is now shipped at reference parity** (`NFKMLXStableAudioGenerator`):
  t5-base and two seconds conditioners condition a 1.05B-parameter latent diffusion transformer over
  the Oobleck waveform autoencoder, sampled by the cosine-schedule DPM-Solver++ SDE. On the released
  weights the transformer reads 0.9999999999899 or better, and the waveform, teacher-forced from the
  reference's own noise, reads 0.9999999958 or better. The transformer fine-tunes with
  stable-audio-tools' own LoRA recipe.
- **SD 3.5** and **Stable Audio Open** carry the Stability AI Community License, which is free below
  USD 1M annual revenue and not fully permissive above it. Both catalog entries record it, and
  `Docs/companions.md` states its terms.

## Tier 3 — strategic frontier, high cost

| Model | Vendor | Task | Architecture | License | Reference | Effort |
|-------|--------|------|--------------|---------|-----------|--------|
| **Codestral-Mamba 7B** — SHIPPED (`NFKMLXMamba`) | Mistral | Code LLM | Pure Mamba-2 SSM, linear-time, 256k context | Apache-2.0 | transformers `Mamba2ForCausalLM` (CPU) | High |
| **Granite 4.0-H** — SHIPPED (`NFKMLXGraniteHybrid`) | IBM | LLM | Hybrid Mamba-2 SSM, sparse attention, MoE in H-Small | Apache-2.0 | HF `transformers` (`GraniteMoeHybrid`) | High |
| **Nemotron Nano 2 (9B/12B v2)** — SHIPPED (`NFKMLXNemotronH`) | NVIDIA | LLM | Nemotron-H hybrid: Mamba-2 layers, ReLU-squared MLP, few NoPE attention layers | NVIDIA Open Model License | HF `transformers` (`NemotronH`) | High |
| **BAGEL-7B-MoT** — PRIORITY 1 (scheduled) | ByteDance | Any-to-any understand and generate | Mixture-of-Transformer-Experts, dual VAE + ViT encoders | Apache-2.0 | `ByteDance-Seed/BAGEL` (official repo) | High |
| **Phi-4-multimodal** — SHIPPED (`NFKMLXPhi4MM`) | Microsoft | Text + vision + audio | Phi-4-mini decoder + SigLIP-style vision + Conformer audio + mixture-of-LoRAs | MIT | the release's remote code (transformers 4.46.1) | High |
| **HunyuanVideo / Hunyuan3D** | Tencent | Text-to-video / image-to-3D | MMDiT + 3D causal VAE (video); flow-based shape DiT + PBR paint (3D) | Tencent Hunyuan Community | HF `diffusers` (video) / official repo (3D) | High |

Notes:

- The **Mamba / SSM track** is the highest-leverage strategic bet. It introduces the toolkit's first
  state-space layer, and one selective-scan (SSD) implementation serves Codestral-Mamba, Granite 4.0-H,
  and Nemotron Nano 2. The cost is real: Mamba-2's selective scan has no fused MLX kernel and the
  official references are CUDA-only. **Codestral-Mamba is now shipped at reference parity** (`NFKMLXMamba`, measured against transformers'
  `Mamba2ForCausalLM` on the CPU rather than the CUDA references — a float/bf16 path needs no fused
  kernel), which delivers the selective-scan primitive. **Granite 4.0-H is now shipped at reference
  parity** (`NFKMLXGraniteHybrid`, reusing that mixer verbatim for its Mamba layers and adding NoPE
  grouped-query attention, the routed mixture of experts, and Granite's scalar multipliers), the first
  hybrid Mamba-attention decoder and the first on-device language-decoder fine-tune. **Nemotron Nano 2 is
  now shipped at reference parity** (`NFKMLXNemotronH`, reusing that mixer verbatim for its Mamba layers
  and adding NoPE grouped-query attention and a ReLU-squared feed-forward, one mixer per block from
  `hybrid_override_pattern`, no scalar multipliers, its Mamba gated norm grouped by `n_groups`): tiny
  logit cosine 1.0, structural parity across all 341 tensors of Nemotron-Nano-9B-v2, and the same
  on-device LoRA fine-tune. This closes the SSM/hybrid track — one selective-scan mixer now serves all
  three (Codestral-Mamba, Granite 4.0-H, Nemotron Nano 2).
- **BAGEL** is the scheduled priority-1 port (permissive Apache-2.0, runnable official reference). Its
  weights download to the model store (`/Volumes/InferKit Models`), as for every scheduled port.
- **BAGEL** and **Phi-4-multimodal** are large multi-component integrations whose novelty concentrates
  in one part (the Mixture-of-Transformer routing; the audio Conformer and mixture-of-LoRAs).
  **Phi-4-multimodal is now shipped at reference parity** (`NFKMLXPhi4MM`) in all four of its modes
  (text, speech, vision, and vision with speech), measured against the release's own remote code on the
  released weights with token-exact answers from raw inputs. Its decoder reuses `NFKMLXLanguageNet`,
  which gained partial rotary and LongRoPE; the new work is the Conformer speech tower, the NaViT SigLIP
  embedding and Phi-3.5's HD layout, the runtime mixture-of-LoRAs layer, and both preprocessors.
- **Hunyuan3D** is a 3D-asset model with no covered analog. The Tencent Community License excludes the
  EU, UK, and South Korea and bans training competitors, so it is not truly open. The permissive
  alternatives are surveyed under [3D asset generation candidates](#3d-asset-generation-candidates).

## Updates to shipped families (Tiers A–C)

Tiers 1–3 survey families new to the toolkit. Tiers A–C come from a second survey, taken on
2026-09-21 against [the model index](model-index.md), of upstream releases that update a family InferKit
already ships. Each release is sorted by the work it needs. Every item was re-verified against the
Hugging Face detail endpoint before work started, and that check corrected several of the survey's
claims; the tables below carry the verified facts.

### Tier A — successor weights on a shipped architecture

| Update | Vendor | License | Status |
|--------|--------|---------|--------|
| **Parakeet-TDT 0.6B v3** — SHIPPED (`NFKMLXParakeet`) | NVIDIA | CC-BY-4.0 | Measured on the released model; its 8192-piece vocabulary sizes the net, and it transcribes 25 European languages |
| **Chatterbox Multilingual v3** — SHIPPED (`NFKMLXChatterbox`) | Resemble AI | MIT | The multilingual text layer and T3 are measured on the released weights; the backend prefers the multilingual release when a directory holds one |
| **Gemma 4 31B** — SHIPPED (`NFKMLXGemmaLanguage`) | Google | Apache-2.0 | Structural across all 832 tensors, plus a numeric probe of the first 6 released layers and bf16 records on cuts. The whole 31B exceeds a 32 GB machine |
| **RF-DETR segmentation** — SHIPPED (`NFKMLXRFDetrSegmentationNet`) | Roboflow | Apache-2.0 | Every released `rf-detr-seg-*` size, nano through xxlarge |
| **Wan 2.5, 2.6, 2.7, 3** | Alibaba | — | Not released as open weights. The `Wan-AI` organization publishes nothing past Wan 2.2 (its newest repositories are Wan2.2-Animate-2-14B and Wan-Dancer-14B); Hub repositories named for Wan 2.5 and 2.6 hold no files (checked 2026-11-26) |
| **LCM and SDXL-Lightning** — SHIPPED (`NFKMLXSDLoRA`, `NFKMLXSDTextToImageConfiguration.withSampler`) | Latent Consistency / ByteDance | MIT (LCM Dreamshaper full UNet), openrail++ (LCM-LoRA, Lightning) | Adapters over the shipped SD 1.5 and SDXL bodies, merged into `NFKMLXSDUNet` from the kohya and PEFT key layouts. Measured end to end against diffusers with the adapter fused: LCM-LoRA on SD 1.5 image cosine 0.99999858, SDXL-Lightning four-step on SDXL base 0.99999917, and the whole LCM Dreamshaper v7 distillation 0.99999278 (`.latentConsistency15`, the guidance projection) |
| **SD 3.5 Large Turbo** — SHIPPED (`sd3.5-large-turbo`, `NFKMLXSD3Generator`) | Stability AI | Stability Community, gated | Shares the Large geometry, autoencoder, and text encoders byte for byte. The released transformer is measured on a four-block cut against diffusers at float32 (velocity 0.99999999999950), and the same pass records Large (0.99999999999951). The registry and catalog run it at 4 steps and a guidance of 0 |
| **Hyper-SD** — SHIPPED (`NFKMLXSDLoRA`, `NFKTCDScheduler`, six catalog adapters) | ByteDance | The SD adapters are under ByteDance's CreativeML Open RAIL++-M License (use restrictions); the FLUX adapters carry FLUX.1 [dev] non-commercial terms and are not taken | The SD 1.5 and SDXL adapters merge through the LoRA reader: the 4-step files under trailing DDIM without guidance, the CFG-preserved 8-step files at guidance 5, and the unified files under the trajectory consistency sampler. Measured end to end against diffusers with the adapter fused: SD 1.5 4-step image cosine 0.99999862, SDXL 4-step 0.99999953, SD 1.5 8-step CFG 0.99999558, SDXL 8-step CFG 0.99999947, SD 1.5 unified 0.99999725, SDXL unified 0.99999938 |
| **Qwen-Image 2.1 Turbo** — QUEUED | Alibaba Qwen | Qwen Research License (non-commercial), not gated | `Qwen/Qwen-Image-2.1-Turbo` is a full-weight distillation of the shipped `QwenImage21Transformer2DModel`: the transformer config matches the base exactly, and the autoencoder (bf16 here, float32 in the base) and the Qwen3-VL 8B text encoder are the base's. It samples eight fixed sigmas from `model_index.json` (`sample_sigmas`, 1.0 → 0.414568) at a static shift of 1.0 with no terminal stretch and CFG 1. `NFKMLXFlowMatchConfiguration` has no field for a fixed sigma list, so the work is that field, a `.qwenImage21Turbo` preset, a released-weight parity run (transformer 14.2 GB bf16), and a release row. The oracle needs diffusers with PR #14950 (fixed sampling sigmas) |
| **Granite Speech 5.0-2B** | IBM | Apache-2.0, not gated | Unscheduled. `ibm-granite/granite-speech-5.0-2b` at `ec49ca6b`, created 2026-10-07: 2.31B parameters, 4.63 GB bf16, plus a 0.41 GB `out_llm.safetensors`. The class (`GraniteSpeechForConditionalGeneration`) and the three component model types are the ones `NFKMLXGraniteSpeech` reads. Against the shipped 3.3-2b config the projector is unchanged and the encoder differs only in `output_dim` (348, was 256), which the loader reads. The decoder is the dense `granite` type at the granite-4.0-1b-base geometry: 40 layers, 2048 wide, 16 heads with 4 key-value heads, intermediate 4096, a 100,353-token vocabulary, untied embeddings, `rope_theta` 10000, and YaRN scaling (factor 4, 4096 original positions). `has_lora_adapter` is false, so no adapter folds. The loader reads no `rope_scaling` today, and `NFKMLXRoPEScaling` implements YaRN. The work is that field, a check of the Granite 4.0 tokenizer and chat template against the role markers the backend fixes, and a released-weight parity run against transformers 4.57. The release adds Japanese, language-identification prompts, and keyword lists of up to 2000 entries. `out_llm.safetensors` has the size of a 1024 × 100,353 float32 matrix, the encoder's BPE CTC head; the card does not say what reads it |
| **Parakeet Ultra** | Moondream | CC-BY-4.0, not gated | Unscheduled. `moondream/parakeet-ultra` at `73175eb7`, created 2026-09-22: 0.63B parameters, 1.26 GB float16. A post-training of Parakeet-TDT 0.6B v3 over the same 25 languages. Its `config.json` is byte-identical to `nvidia/parakeet-tdt-0.6b-v3`'s (`ParakeetForTDT`: 24 layers, 1024 wide, 8193 tokens, durations 0 to 4), so the network is the shipped `NFKMLXParakeetNet`. The release is transformers-layout safetensors with a `tokenizer.json`, and `NFKMLXParakeet` reads an unpacked `.nemo` with a `*_tokenizer.vocab`. The work is a reader for the transformers key layout and the piece table, then a released-weight measurement. The card runs the model in Moondream's Photon runtime |
| **Fluid Speech Pro** | FluidVoice | CC-BY-4.0, not gated | Unscheduled. `FluidVoice-Labs/fluid-speech-pro` at `46027a3b`, created 2026-10-30: 0.63B parameters, built on Parakeet-TDT 0.6B v3 and Parakeet Ultra. Its `config.json` differs from NVIDIA's in `layerdrop` (0.0, was 0.1) and the transformers version only. The repo ships a 2.63 GB `.nemo`, the form `NFKMLXParakeet` reads, beside a 2.51 GB float32 safetensors copy. The work is a measurement on the released weights. Its `NOTICE` gives the attribution line a user reproduces |

Notes:

- The three rows were ordered on 2026-10-15: the LoRA reader first because it serves every distillation
  and community adapter at once, SD 3.5 Large Turbo second as a measurement over shipped code, Hyper-SD
  last under the restrictive-license rule. All three shipped by 2026-10-17; the Hyper-SD SD half's
  license was read from the release's LICENSE.md before it was listed.
- The survey expected RF-DETR detection sizes above large and a keypoint head. Neither is published on
  Hugging Face; the xlarge and xxlarge releases are segmentation checkpoints, and those ship.
- Wan 2.7 was announced as API-only. Its audio output would be a new stage, so it moves to Tier B if
  its weights are released.
- The Granite Speech 5.0, Parakeet Ultra, and Fluid Speech Pro rows were checked on 2026-11-18 against
  the Hugging Face detail endpoint, and each `config.json` was diffed against the shipped release's.
  None is scheduled. The rest of that date's speech survey is under
  [Speech recognition, speech-to-speech, and enhancement candidates](#speech-recognition-speech-to-speech-and-enhancement-candidates).

### Newer releases of the shipped video families

Checked on 2026-11-26 against the Hugging Face detail endpoint and a real file of each repository. Every
Wan release below shares umT5's `.pth`, the Wan 2.1 or 2.2 autoencoder's `.pth`, and the tokenizer with
Wan-AI's own releases byte for byte, which `NFKMLXWanOriginalRelease` reads. Restrictive licenses go last.

| Release | Repository @ commit | License | Size | Reference | Status |
|---|---|---|---|---|---|
| **Wan 2.2 Fun Control, InP, Control-Camera (5B, A14B)** — SHIPPED (`NFKMLXWanFunGenerator`) | `alibaba-pai/Wan2.2-Fun-5B-Control` @b8bc1a65, `-5B-InP` @d3e911d5, `-5B-Control-Camera` @4dde4056, `-A14B-Control` @297be6d5, `-A14B-InP` @2d27b954, `-A14B-Control-Camera` @da1f119d | Apache-2.0 | 24 GB (5B), 69 to 71 GB (A14B) | VideoX-Fun (diffusers has no Fun pipeline) | At reference parity on test-dev releases; LoRA against DiffSynth-Studio (A14B) and VideoX-Fun (5B) |
| **Wan 2.2 S2V-14B** — SHIPPED (`NFKMLXWanS2VGenerator`, `wan2.2-s2v-14b`, 2026-11-26) | `Wan-AI/Wan2.2-S2V-14B` @dab4e9c5 | Apache-2.0 | 49.2 GB (transformer 32.6 GB bf16, wav2vec2-large-xlsr-53-english) | Wan-Video/Wan2.2 `speech2video.py` (diffusers has none); DiffSynth-Studio trains it | An audio injector (`audio_inject_layers`, AdaIN), a frame packer for motion frames, and the wav2vec2 encoder over the shipped Wan network |
| **Wan 2.2 VACE-Fun A14B** — SHIPPED (`NFKMLXWanFunGenerator`, `wan2.2-vace-fun-a14b`, 2026-11-26) | `alibaba-pai/Wan2.2-VACE-Fun-A14B` @4438caab | Apache-2.0 | 81.2 GB | VideoX-Fun `pipeline_wan2_2_vace_fun.py`; DiffSynth-Studio trains it | VACE context blocks over the A14B experts; Wan 2.1 VACE is not shipped either |
| **Wan-Dancer-14B** — SHIPPED (`NFKMLXWanDancerGenerator`, `wan-dancer-14b`, 2026-11-26) | `Wan-AI/Wan-Dancer-14B` @85ce88dd | Apache-2.0 | 85.7 GB (global and local models, 34.5 GB each bf16) | Wan-Video/Wan-Dancer (inference only); DiffSynth-Studio trains both stages (`lora/Wan-Dancer-14B-local.sh`, `-global.sh`) | Music to dance: a music encoder and injector, a reference-image projector, and a global head over the Wan 2.1 I2V geometry |
| **Self-Forcing (Wan 2.1 T2V 1.3B)** — SHIPPED (`NFKMLXSelfForcingGenerator`, `self-forcing-dmd`, 2026-11-28) | `gdhe17/Self-Forcing` @2f8b7792 | Apache-2.0 | 5.68 GB per checkpoint (pickle `.pt`) | guandeh17/Self-Forcing (`CausalInferencePipeline`, the DMD trainer); VideoX-Fun `wan2.1_self_forcing` | A block-causal autoregressive sampler with a key-value cache over the shipped 1.3B network |
| **Krea Realtime 14B** — SHIPPED (`NFKMLXKreaRealtimeGenerator`, `krea-realtime-14b`, 2026-11-28) | `krea/krea-realtime-video` @9a2ceea2 | Apache-2.0 | 28.6 GB transformer (float16) | the repository's own modular blocks (`WanRTBlocks`, diffusers 0.36 or later); DiffSynth-Studio trains it | Self-Forcing's sampler at Wan 2.1 14B |
| **SkyReels V2 DF (1.3B, 14B 540P, 14B 720P)** — SHIPPED (`NFKMLXSkyReelsV2Generator`, `skyreels-v2-df` · `-14b-540p` · `-14b-720p`, 2026-11-28) | `Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers` @958acd63, `-14B-540P-Diffusers` @34d48e43, `-14B-720P-Diffusers` @3d2ebd78 | Skywork Community License (commercial use under its terms) | 29 GB, 80 GB, 80 GB (float32) | diffusers `SkyReelsV2DiffusionForcingPipeline` and its image-to-video and video-to-video peers; no trainer publishes a recipe | Diffusion forcing for long video: per-frame noise levels, block-causal attention, and a frame-rate embedding |
| **SkyReels V3 (R2V-14B, V2V-14B, A2V-19B)** — R2V SHIPPED (`NFKMLXSkyReelsV3ReferenceGenerator`, `skyreels-v3-r2v-14b`, 2026-11-28); V2V SHIPPED (`NFKMLXSkyReelsV3ExtensionGenerator`, `skyreels-v3-v2v-14b`, 2026-11-28); A2V SHIPPED (`NFKMLXSkyReelsV3AvatarGenerator`, `skyreels-v3-a2v-19b`, 2026-11-28), restrictive license | `Skywork/SkyReels-V3-R2V-14B` @8df04fa9, `-V2V-14B` @68def611, `-A2V-19B` @fdad4053 | Skywork Community License | 52 GB, 69 GB (plus a 28.6 GB shot transformer), 56 GB | SkyworkAI/SkyReels-V3 (custom classes such as `SkyReelsC1WanI2v3DModel`, not in diffusers) | Reference-, video-, and audio-to-video over Wan geometries |
| **CausVid** — NOT PLANNED | `tianweiy/CausVid` @b545eb27 | CC-BY-NC-4.0 | 121.6 GB (`.pt` checkpoints and LMDB datasets) | tianweiy/CausVid | Self-Forcing supersedes it on the same Wan 2.1 1.3B base with an Apache-2.0 license (decision 2026-11-26) |
| **LTX-2.3 distilled 1.1** — SHIPPED (`NFKMLXLTX2Variant.ltx23Distilled11`, `ltx-2.3-distilled-1.1`, 2026-11-28), restrictive license | `Lightricks/LTX-2.3` @c1521179 (`ltx-2.3-22b-distilled-1.1.safetensors`, `-distilled-lora-384-1.1`, `ltx-2.3-spatial-upscaler-x2-1.1`, `-x1.5-1.0`, `ltx-2.3-temporal-upscaler-x2-1.0`) | LTX-2 Community License | 46.2 GB single file; LoRA 7.6 GB; upscalers 2.4 GB | diffusers `LTX2Pipeline` over a conversion | A refresh of the distilled transformer: the shipped `ltx-2.3` reads the dev transformer (`diffusers/LTX-2.3-Diffusers` equals `ltx-2.3-22b-dev` tensor for tensor), and against dev every distilled-1.1 component but the transformer is byte-identical |

Notes:

- No LTX-2.x point release follows LTX-2.5: the commits of 2026-11-26 on `Lightricks/LTX-2.5` and
  `-Diffusers` change the model card only, and every Lightricks repository created since is a LoRA, an
  IC-LoRA, or `Lightricks/LTX-2-Marking` (an MIT watermark embedder and detector, not a generator).
- VideoX-Fun's Inpaint pipeline decides its 5B path by `transformer.config.dim == 3072`, so a test-dev
  release that reduces the width takes the other path; the 5B InP test-dev keeps the released width.

### Tier B — same vendor, new architecture

| Model | Vendor | License | Status |
|-------|--------|---------|--------|
| **DeepSeek V4.1 Flash** — SHIPPED (`NFKMLXDeepSeek`) | DeepSeek | MIT | The decoder, image tower, aligner, and DSpark draft stack match the release's own `inference/model.py`, bit-exact in bf16. Experts and n-gram tables page. The full released weights (510.3 GB) are not in the model store, and the release is held structurally, not run |
| **Mistral 5 Nano / Flash (preview)** — CANDIDATE | Mistral AI with NVIDIA | Mistral Ecosystem Open-Weight 5 License (`license: other`, a modified MIT), not gated | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B, 6.7B active, 63.3 GB) and `mistralai/NemoChonk-Flash-422B-A24B-Preview` (422.1B, 24.1B active, 258.3 GB), released 2026-12-16 in Mistral's native layout (`params.json`, `consolidated-*.safetensors`, `tekken.json`; no `config.json`). Nano: 72 layers, width 3072, 16 heads over one key-value head of 256, 512 routed experts top-10 plus one shared expert through a 768-wide latent, squared-ReLU, `dsa` (top-2048, fp8 indexer), `gdp`, and a `hybrid_layer_pattern`, a 30-layer vision tower (patch 14, image 1540), a 3-deep multi-token-prediction head, vocabulary 262,144, context 1,048,576. Routed experts are MXFP4; Nano's other weights are fp8 e4m3. No `transformers` or vLLM reference is named yet, and the `dsa`, `gdp`, and layer-pattern fields are undefined on the pages read 2026-12-18 |
| **Qwen3.8-Flash-Next** — SHIPPED (`NFKMLXQwen4Exp`) | Alibaba Qwen | other | The `qwen4_exp` architecture at reference parity on a tiny oracle; the 180B release is held structurally |
| **FLUX.2 [dev]** — PARTIAL (`NFKMLXFlux2`) | Black Forest Labs | FLUX Non-Commercial, gated | [klein] 4B runs end to end at released-weight parity. [dev] needs Mistral-Small 3 as its text encoder and a 60 GB bf16 transformer, which exceeds a 32 GB machine |
| **LTX-2.5** — SHIPPED (`NFKMLXLTX2Generator`, `ltx-2.5`, `ltx-2.5-full`) | Lightricks | LTX-2.x Community License, gated | End to end with LTX-2.3: every stage at reference parity, the distilled transformer's sigma schedule and unguided defaults, the SFT `transformer_full/` guided over the dynamically shifted schedule, the duration head and the prompt enhancer on their released weights, and LoRA / QLoRA fine-tuning against Lightricks' trainer with both autoencoders' encoders. Not built here: the diffusion decoder and the latent upsamplers |
| **FLUX 3 Image Klein** — SHIPPED (`NFKMLXFlux3`, `flux-3-image-klein`, `flux-3-image-klein-base`) | Black Forest Labs | `flux-kommunity-license` (commercial use of outputs only under US$5M annual revenue), gated | Both releases end to end at reference parity: the distilled flow map (16 steps, no guidance) and the base (50 steps, CFG 3.5). The transformer `Flux3Transformer2DModel` (5.55B; per-mode blocks over the image, the reference images, and the text, then 28 joint single blocks) reads 0.99978829 distilled and 0.99950256 base on the released weights at bfloat16. The Qwen3-VL 4B text conditioning reads 0.99999999999986 at float32 on the released encoder, and FLUX.2's autoencoder, stored at float32 in this release, decodes at 0.99999999998723. References and boxes reach it from Objective-C, and the prompt upsampler `flux-3-image-klein-pup` (a Qwen3.5-9B, Apache-2.0) is reached through the `@objc` protocol `NFKMLXFlux3PromptUpsampler`. The base release fine-tunes with diffusers' DreamBooth LoRA trainer recipe. Reference: diffusers 0.42.1 `Flux3Transformer2DModel`, its pipeline's text step, and `train_dreambooth_lora_flux3_klein.py` |
| **Nemotron 3.5 Super VL** — NICE TO HAVE (MoE layers QUEUED) | NVIDIA | OpenMDW 1.1, not gated | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, 124.45B parameters, 248.9 GB bf16, which exceeds a 32 GB machine at any useful precision. The language model is `nemotron_h` with 88 blocks: 40 Mamba-2, 40 MoE, 8 attention. The MoE is a latent MoE (`moe_latent_size` 1024) with 512 routed experts, top-22, one shared expert, ReLU-squared, and `routed_scaling_factor` 5.0. The image tower is C-RADIO ViT-H with an InternVL-style projector. Reference: transformers `nemotron_h_omni` (5.18+). The near-term piece is the MoE layer in `NFKMLXNemotronH`: `layerKinds(fromPattern:)` already parses `E`, but the layer builds a dense `NFKNemotronMLP` for it, so an MoE checkpoint loads into the wrong network. The whole release can then be held structurally, as DeepSeek V4.1 Flash is. `NVIDIA-Nemotron-3.5-Bolt-74B-A9B` and its 24GB variant are smaller siblings whose configs are not yet checked |

Notes:

- DeepSeek released `deepseek-ai/DeepSeek-V4.1-Flash-1214` on 2026-12-14 (sha `1589ebaa`, MIT), the
  checkpoint behind the API's `deepseek-flash` from that date, after `-1017` on 2026-11-10. Both keep the
  original's `deepseek_v41` config and parameter counts (763,205,315,794), so the shipped loader and its
  structural check apply. The chat template changed: `reasoning_effort` maps through an `effort_map`
  (`none`/`medium`/`high`/`xhigh` 75, `minimal`/`low` 50, `max` 100), `thinking` and `enable_thinking`
  are aliases, tool names may carry a `ns::` namespace, task tokens (`<｜action｜>`, `<｜query｜>`,
  `<｜read_url｜>`) appear, and tool results render through a `content_blocks` branch. The backend reads
  each release's own `chat_template.jinja`. Neither `-1017` nor `-1214` is in the catalog or the
  download factories' release list yet (checked 2026-12-18 against the Hugging Face detail endpoint).
- The survey described DeepSeek V4.1 Flash as a 552B causal encoder-decoder. The release is a 763B
  decoder that extends V4 with n-gram memory, a vision tower, and DSpark speculation. V4 Flash and V4
  Pro, including the Pro 0813 draft stack, were brought to the same release-code parity alongside it.
- FLUX.2 [dev] is gated with automatic approval. Accepting its license is a user action, and it releases
  the headers the structural check still lacks. LTX-2.5's gate was accepted on 2026-10-31.
- The FLUX 3 Image Klein and Nemotron 3.5 Super VL rows, and the Qwen-Image 2.1 Turbo row in Tier A,
  were checked on 2026-10-16 against the Hugging Face detail endpoint. The FLUX 3 Klein repos are gated
  with automatic approval. The ungated `unsloth/flux-3-image-klein` and `unsloth/flux-3-image-klein-base`
  mirrors match the BFL files by LFS sha256, and the released-weight measurements were made on them.
  No other FLUX 3 member (full Image, Video, Dev) has open weights.

### Adjacent new families

The survey also named two families new to the toolkit that sit next to shipped surfaces. Krea 2 was
added on 2026-10-16, Seed-X and pplx-decider shipped on 2026-10-23, and HY-MT on 2026-10-27:

| Model | Vendor | License | Status |
|-------|--------|---------|--------|
| **Qwen3-VL-Embedding / Reranker 2B** — SHIPPED (`NFKMLXQwen3VLEmbedder`, `NFKMLXQwen3VLReranker`) | Alibaba Qwen | Apache-2.0 | Text and image retrieval at reference parity, on the embeddings and rerank surfaces |
| **Qwen-Image 2.1** — SHIPPED (`NFKMLXQwenImagePipeline`) | Alibaba Qwen | Qwen Research License (non-commercial) | End to end: the transformer, the Wan 2.2-derived autoencoder, and the Qwen3-VL 8B text encoder |
| **Seed-X PPO / Instruct 7B** — SHIPPED (`NFKMLXSeedX`) | ByteDance Seed | OpenMDW-1.0 | A Mistral 7B trained to translate among 28 languages, on the translation surface. Both releases translate token-exact against transformers at bfloat16, and four-beam search (`NFKMLXParameterBeamCount`) returns transformers' best hypothesis token-exact |
| **HY-MT1.5 / Hy-MT2 1.8B and 7B, Hy-MT2 30B-A3B, Hunyuan-MT 7B, Hunyuan-MT-Chimera 7B** — SHIPPED (`NFKMLXHYMT`) | Tencent | Tencent HY Community License (HY-MT1.5) and Tencent Hunyuan Community License (Hunyuan-MT), which exclude the EU, UK, and South Korea; Apache-2.0 (Hy-MT2) | Dense Hunyuan decoders (`hunyuan_v1_dense`) trained to translate among 38 languages, on the translation surface, and Hy-MT2's 30B-A3B mixture of experts (`hy_v3`, 60 GB), whose experts page. The generations share their 7B geometry, tokenizer, and chat template. Chimera fuses candidate translations into one |
| **pplx-decider v1.2 (Flash, 27B)** — SHIPPED (`NFKMLXPplxDecider`) | Perplexity | Apache-2.0 | A Qwen3.5 text model with bidirectional full attention and a readout, on the typed-decisions surface. Flash matches the release's own `pplx_decider` at float32 (readouts 0.999999999999) and decides every question the same at bfloat16. The 27B loads packed to 4 bits and decides every question the same as the float32 reference |
| **Krea 2 (Raw, Turbo)** — QUEUED, lowest priority on license grounds | Krea | Krea 2 Community License: commercial use only under US$1M company-wide annual revenue, an enterprise license above it, and required content filtering for deployers. Gated with automatic approval | `krea/Krea-2-Raw` (52 steps, CFG 3.5) and `krea/Krea-2-Turbo` (distilled, 8 steps, CFG 0), released 2026-06-22. The transformer `Krea2Transformer2DModel` is new: a single-stream DiT over one `[text, image]` sequence, 28 blocks, 6144 wide (48 heads of 128), grouped-query attention with 12 KV heads, a sigmoid output gate on attention, q/k RMS norms, SwiGLU 16384, a three-axis rotary (32/48/48, θ 1000), and a shared timestep projection plus a per-block six-way scale-shift table. Text runs through a fusion stage: Qwen3-VL 4B hidden states at 12 layers (2, 5, …, 35) pass two blocks that attend across the layer axis per token, a linear projector collapses the axis, and two refiner blocks attend across tokens. About 13B parameters, 26.3 GB bf16. The text encoder is `Qwen3VLModel` at the 4B geometry, read by the shipped `NFKMLXQwen3VL`. The autoencoder is `AutoencoderKLQwenImage` at the Wan 2.1 geometry the shipped `.wan21` configuration runs (16 latent channels); its file is not byte-identical to Qwen-Image's. The sampler is flow matching with dynamic shifting over the 256…6400 sequence range (base 0.5, max 1.15). Reference: diffusers `Krea2Pipeline` (PR #14045, git main since 2026-06-22) and krea-ai/krea-2 (Apache-2.0 code). The bf16 transformer leaves little room on 32 GB beside the text encoder, so a float32 comparison needs a truncated cut. Krea 2 LoRAs are numerous on the Hub, which makes the LoRA reader relevant once the transformer ships |

Notes:

- The Krea 2 repos are gated and the license is not yet accepted. The ungated `Jinstudio/Krea-2-Raw`
  and `Jinstudio/Krea-2-Turbo` mirrors match every Krea safetensors file by LFS sha256, and the row's
  configuration facts come from them. Raw and Turbo share the text encoder and autoencoder files.

### Tier C — no action

Checked on 2026-09-21 and left alone:

- **Whisper.** No new open checkpoint. The 2026 OpenAI transcription models are API-only.
- **gpt-oss.** No weights since 120b and 20b.
- **Kokoro.** No new architecture release.
- **BiRefNet.** The "2026.2" listing is a third-party host's packaging, not an upstream release.
- **Wan 2.6.** Closed.
- **SAM 3 / 3.1.** Public weights under Meta's custom SAM License. The recorded decision to skip on
  license terms stands.

Checked on 2026-10-16 and left alone:

- **Krea 3.** API and app only. The `krea` organization holds Krea 2 releases and no Krea 3 repository.
  Krea 2 is listed under [Adjacent new families](#adjacent-new-families).
- **Meta Muse Wonder.** API only.
- **Microsoft MAI-Base-2.** A 2.8T mixture-of-experts base model with no public weights.
- **Ultramarine 1 Flash** (Paper Instruments). A post-training of `zai-org/GLM-5.3-Flash`, API only
  until its announced weight release.
- **Meta Muse Spark Open.** Open weights (`meta-models/Muse-Spark-Open-816B-A42B`, Muse Model License,
  gated with manual approval) at 822B parameters and 1.6 TB bf16. Its dense sibling
  `meta-models/Muse-Glimmer-30B` (Apache-2.0, 29.8B) is the member that fits a 32 GB machine.

Checked on 2026-11-06 and left alone:

- **Kimi K3.1 Pro.** Open weights (`moonshotai/Kimi-K3.1-Pro`, created 2026-11-02, not gated) under
  Moonshot's own `kimi-k3.1-pro` license, a modified MIT with conditions for large hosted services.
  2.78T parameters in 96 MXFP4 shards, 1561.4 GB. The config is `kimi_k31` over a `kimi_linear` text
  model: 93 layers, 7168 wide, 896 routed experts with 16 per token and 2 shared, sigmoid routing, and
  a 1,048,576-token context. It exceeds a 32 GB machine at any precision. Remote use through the
  `/chat/completions` presets is already covered.

## Text-to-speech candidates

Surveyed on 2026-09-26, and again on 2026-11-18 for the releases since, against the Hugging Face
detail endpoint (`/api/models/<repo>?blobs=true`).
The goal is long-form narration above the shipped Chatterbox and Kokoro. Download is the size of the
weights a port needs: duplicate formats, optimizer states, and training shards are excluded. Several
releases postdate the survey author's knowledge, so audition samples before committing to a port.
The 2026-11-18 rows sit at the end of the priority 2 and priority 3 tables, and none of them is
scheduled.

Priority rules:

- Priority 1 is scheduled. Its weights are downloaded to the model store (`/Volumes/InferKit Models`)
  at the pinned revisions below.
- Priority 2 is permissive and unscheduled.
- Priority 3 holds every model whose weight license is non-commercial, research-only, or undeclared. A
  restrictive license keeps a model at priority 3 unless the user asks for that model by name. A model
  the user asks for is ported in full, with the fixes it surfaces along the way.

### Priority 1 — scheduled (permissive)

| Model | Vendor | Download | License | Reuses or needs | Revision |
|-------|--------|----------|---------|-----------------|----------|
| **Chatterbox-Turbo** | Resemble AI | 4.0 GB repo (1.9 GB T3 + 1.06 GB S3Gen or its meanflow variant) | MIT | The shipped Chatterbox voice encoder, tokenizer, and S3Gen; the new work is the turbo T3 and the meanflow S3Gen | `749d1c1a` |
| **Chatterbox-Nano** | Resemble AI | 3.0 GB repo (0.87 GB T3 + the same S3Gen pair) | MIT | As Turbo | `71ccd1d0` |
| **VibeVoice-1.5B** | Microsoft | 5.4 GB | MIT | The Qwen2.5 decoder and tokenizer; the acoustic and semantic tokenizers and the diffusion head are new. Built for long-form, multi-speaker audio. Microsoft withdrew the reference code in 2025; confirm a runnable reference before starting | `c00898d2` |
| **VibeVoice-Realtime-0.5B** | Microsoft | 2.0 GB | MIT | The streaming member of the same family | `6bce5f06` |
| **Qwen3-TTS 12Hz 1.7B** (Base, CustomVoice, VoiceDesign) — SHIPPED (`NFKMLXQwen3TTS`) | Alibaba Qwen | 4.5 GB each | Apache-2.0 | The Qwen3 decoder; each repo carries its own 0.68 GB 12 Hz speech tokenizer | `fd4b2543`, `0c0e3051`, `5ecdb673` |
| **Qwen3-TTS 12Hz 0.6B** (Base, CustomVoice) — SHIPPED (`NFKMLXQwen3TTS`) | Alibaba Qwen | 2.5 GB each | Apache-2.0 | As 1.7B | `5d839924`, `85e237c1` |

### Priority 2 — potential (permissive)

| Model | Vendor | Download | License | Reuses or needs |
|-------|--------|----------|---------|-----------------|
| **Orpheus 3B** | Canopy Labs | 15.1 GB float32 (~7.5 GB bf16); gated=auto | Apache-2.0 | Llama decoder and the shipped SNAC codec |
| **Dia-1.6B** | Nari Labs | 6.4 GB | Apache-2.0 | The shipped DAC codec |
| **CSM-1B** | Sesame | 6.2 GB; gated=auto | Apache-2.0 | Llama decoder; needs Mimi (Tier 1) |
| **Kyutai TTS 1.6B (en/fr)** | Kyutai | 4.1 GB | CC-BY-4.0 | Needs Mimi (Tier 1) |
| **Fun-CosyVoice3 0.5B** | Alibaba FunAudioLLM | ~5.4 GB | Apache-2.0 | Qwen decoder; the speech tokenizer ships as ONNX only |
| **CosyVoice2 0.5B** | Alibaba FunAudioLLM | 4.9 GB | Apache-2.0 | As CosyVoice3 |
| **VoxCPM2** | OpenBMB | 5.0 GB | Apache-2.0 | — |
| **Zonos v0.1 (transformer)** | Zyphra | 3.3 GB | Apache-2.0 | — |
| **Maya1** | Maya Research | 6.6 GB | Apache-2.0 | Llama decoder |
| **NeuTTS Air** | Neuphonic | 3.0 GB; gated=auto | Apache-2.0 | — |
| **Confucius4-TTS** | NetEase Youdao | 3.1 GB | Apache-2.0 | — |
| **AuK, AuK-Flash** | Tencent | 6.8 GB each | MIT | — |
| **KugelAudio-0** | KugelAudio | 18.7 GB | MIT | — |
| **Supertonic-3** | Supertone | 0.4 GB | OpenRAIL | Published as ONNX only; needs a conversion step |
| **ZONOS3-Mini** | Zyphra | 2.4 GB in `Zyphra/ZONOS3-Mini-hf`, one checkpoint with the backbone, the `keep2_plain` decoder head, and the speaker encoder. The main repo is 30.9 GB with GGUF and WebGPU copies; its PyTorch files are 15.3 GB and hold the whole codec (`autoencoder/generator.pt`, 7.96 GB) | Apache-2.0 | Supersedes Zonos v0.1 with a new architecture. Reuses the gated delta-rule recurrence of `NFKMLXHybridLanguageNet`. Needs the 11-layer backbone (9 delta-rule layers, 2 attention layers, a latent mixture of 64 experts with 2 per token), 10 codebooks under a delay pattern, the ZAC 1 codec decoder (causal transformer stages and a multi-resolution iSTFT head, 44.1 kHz at 15 Hz), the MECT-B2 speaker encoder, and a SuperBPE tokenizer. 43 languages. Cloning from codec codes needs the codec encoder; the transformers repo clones through the speaker embedding. Reference: the release's remote code (`Zonos3MiniForTextToSpeech`, transformers 4.57 or later) and Zyphra/ZONOS3-Mini |
| **Audio8-TTS-Realistic-Air** | Edge0 | 2.55 GB (1.20 GB bf16 model, 1.35 GB codec); the 3.76 GB GGUF set is excluded | Apache-2.0 | A slow decoder at the Qwen2.5-0.5B geometry (24 layers, 896 wide) emits one semantic token a frame, and a 4-layer fast decoder fills 10 codebooks, the dual-autoregressive design of Fish Audio S2. Needs the fast decoder and the release's own 44.1 kHz codec. 23 languages. Reference: the release's remote code (`ArkttsModel`, transformers 4.57) |
| **Ming-3.0-tts-0.5B** | Ant Group | 3.0 GB | MIT | Qwen2.5-0.5B decoder. Needs a diffusion-transformer head over continuous latents, an audio VAE whose causal encoder and decoder are Qwen2-shaped, and a CAM++ speaker encoder that ships as ONNX only. 44.1 kHz, 7 languages. Reference: inclusionAI/Ming-3.0-tts |
| **Phonon 31M (English)** | Gradium | 0.10 GB, plus the voices in `gradium/phonon-voices` (0.07 GB, Apache-2.0); GGUF copies excluded | Apache-2.0 | Pocket TTS lineage: a 6-layer transformer with a flow-matching head emits one 32-wide continuous latent per 80 ms frame, and a Mimi decoder renders it at 24 kHz. Reuses the Mimi decoder (`NFKMLXMimi`) at a smaller geometry (ratios 6, 5, 4 and 2 transformer layers). Voice cloning is offered through the vendor's studio only. Reference: transformers `GradiumPhononTTSForConditionalGeneration` (git main) |
| **Kitten TTS 2 Mini** | KittenML | 0.39 GB (0.33 GB float32 safetensors, 0.06 GB voice packs); ONNX copies excluded | Apache-2.0 | The `architecture` block of `config.json` equals `NFKMLXKokoroConfiguration.v1` field for field, so the network is the shipped `NFKMLXKokoro`. Tensor names are not checked. Needs the release's phoneme front end (a one-layer BART model and a lexicon) and its `.npz` voice packs. 16 languages, 118 voices. The Nano and Pico siblings narrow the decoder. Reference: the `kittenml` package's PyTorch backend |
| **tiny-voca** | n4ze3m | 0.02 GB; ONNX and GGUF copies excluded | Apache-2.0 | 4.5M parameters, English, two voices. Three small rotary transformers predict durations, pitch, and the cepstra of a source-filter synthesizer; no neural vocoder. Needs the `dizione` phonemizer data (0.005 GB, CMUdict terms). Reference: n4ze3m/tiny-voca |
| **Mithi v1 Flash** | Oomni | 0.20 GB | Apache-2.0 | 11 Indian languages, two voices. Reuses the Kokoro text encoder and iSTFTNet decoder (`NFKMLXKokoro`), fine-tuned. Needs an 18.8M prosody writer, a trimmed indic-bert Albert encoder, and an Indic text normalizer. Reference: the `mithi_tts` package inside the repo |
| **Inflect Mini v3** | Owen Song | 0.14 GB core, plus a 0.011 GB 48 kHz enhancer and a 0.015 GB pitch component | Apache-2.0 for the Inflect-owned weights | 34.3M parameters, English, six voices. A Kokoro-derived network distilled from Kokoro; `config.json` does not state its geometry. The optional voice-tuner enrollment pulls a CC-BY-SA-3.0 encoder and GPL-3.0 dependencies. Reference: the runtime inside the repo |

### Priority 3 — restrictive license (lowest)

| Model | Vendor | Download | License |
|-------|--------|----------|---------|
| **Fish Audio S2 Pro** | Fish Audio | 11.0 GB | Fish Audio research license |
| **Fish Audio S1-mini** | Fish Audio | 3.6 GB; gated=auto | CC-BY-NC-SA-4.0 |
| **Higgs TTS 3 4B** | Boson AI | 9.3 GB | Boson research and non-commercial |
| **IndexTTS-2** | Bilibili | 5.9 GB, plus helper models fetched at run time | undeclared on the card |
| **IndexTTS-2.5** | Bilibili | 5.5 GB | Bilibili model license |
| **Breeze-TTS-2** | BreezeBlue | 7.7 GB | research and non-commercial |
| **F5-TTS v1** | SWivid | 1.35 GB | CC-BY-NC-4.0 |
| **Spark-TTS 0.5B** | SparkAudio | 3.9 GB | CC-BY-NC-SA-4.0 |
| **MaskGCT** | Amphion | 6.6 GB | CC-BY-NC-4.0 |
| **OmniVoice** | k2-fsa | 3.3 GB | undeclared on the card |
| **Fish Audio Drama 3** | Fish Audio | 41.5 GB (39.6 GB of FP8 experts and bf16 weights, 1.87 GB codec), which exceeds a 32 GB machine at the published precision | Fish Audio Community License 1.0: research and non-commercial use, commercial use under USD 500,000 of annual revenue, no hosted service |
| **Phonon 40M** (multilingual; English, French, German, Spanish, and Portuguese siblings) | Gradium | 0.12 GB each; gated=auto | CC-BY-NC-4.0 |
| **Underdog Woof** | Conway Research | 0.04 GB, int8 weights in one `.npz`; no float weights are published | Underdog Non-Commercial License 1.0: non-commercial use with attribution, no training on its audio |

The Higgs Audio v2 generation repo (`bosonai/higgs-audio-v2-generation-3B-base`) returned an empty
response on 2026-09-26, and `microsoft/VibeVoice-Large` returned 401.

Notes on the 2026-11-18 rows:

- Fish Audio Drama 3 is a 35.9B-parameter model with 3B active per token: a 40-layer mixture-of-experts
  text backbone of the Qwen3.5 hybrid shape (256 experts, 8 per token) and a 4-layer decoder over 10
  codebooks. Its card names the license `fish-audio-research-license`, and the `LICENSE` file in the
  repo is the Fish Audio Community License Agreement.
- Phonon 40M shares the Phonon 31M class and layout. The gated repo serves its detail record and returns
  401 for its README and `config.json`.
- Underdog Woof runs from a numpy runtime inside its repo, and its decoder is adapted from Mimi's.
- `inclusionAI/Ming-3.0-tts-1.5B` returned 401.
- Creation date and checked revision of each repo: `Zyphra/ZONOS3-Mini` 2026-11-09 `2921b882`,
  `Zyphra/ZONOS3-Mini-hf` 2026-11-11 `e39d30df`, `Edge0/Audio8-TTS-Realistic-Air` 2026-10-14
  `6bf7a980`, `inclusionAI/Ming-3.0-tts-0.5B` 2026-09-22 `7247f4c9`, `gradium/phonon-31m-en`
  2026-10-19 `8f7a37c9`, `gradium/phonon-voices` 2026-10-19 `0ee17205`, `KittenML/kitten-tts-2-mini`
  2026-11-13 `8e89ae2a`, `n4ze3m/tiny-voca` 2026-11-14 `1e732622`, `Oomni/mithi-v1-flash` 2026-11-07
  `94bc455a`, `owensong/Inflect-Mini-v3` 2026-11-10 `fdefa06e`, `fishaudio/drama-3` 2026-10-01
  `78e5ab79`, `gradium/phonon-40m-multilingual` 2026-10-19 `1537ce46`, `ConwayResearch/Underdog-Woof`
  2026-11-05 `be702960`. Only the Phonon 40M repos are gated.

## Speech recognition, speech-to-speech, and enhancement candidates

Surveyed on 2026-11-18 against the Hugging Face detail endpoint (`/api/models/<repo>?blobs=true`), with
each card's README, `config.json`, and license file read. The scope is the releases since 2026-09-20
that take speech in: recognizers, full-duplex speech-to-speech models, and speech enhancers. Download
is the size of the weights a port needs, as in the text-to-speech tables. The priority rules are those
of [Text-to-speech candidates](#text-to-speech-candidates). Nothing in this section is scheduled, so it
has no priority 1 table. Three recognizers load into a shipped network and are listed under
[Tier A](#tier-a--successor-weights-on-a-shipped-architecture): Granite Speech 5.0-2B, Parakeet Ultra,
and Fluid Speech Pro.

### Priority 2 — potential (permissive)

Speech recognition:

| Model | Vendor | Download | License | Reuses or needs |
|-------|--------|----------|---------|-----------------|
| **Nemotron 3.5 Transcribe 30B-A4B** | NVIDIA | 67.5 GB bf16, 34.7 GB FP8, or 21.6 GB NVFP4, each in its own repo | OpenMDW-1.1 | 33.7B parameters, 4.3B active, 40 languages, recordings up to one hour. The backbone is `nemotron_h` with 128 routed experts (6 per token, one shared), so it needs the mixture-of-experts layer `NFKMLXNemotronH` lacks (Tier B, Nemotron 3.5 Super VL). Also new: a 600M transformer speech encoder, a Sortformer speaker encoder, and CTC timestamp heads. Only the NVFP4 release fits a 32 GB machine. Reference: transformers (git main) and NeMo Speech |
| **SOV-Transcribe-1** | Salesforce | 53.3 GB bf16, which exceeds a 32 GB machine at the published precision | Apache-2.0 | 26.6B parameters, 4.6B active, 7 languages. Every part is shipped: the Whisper large-v3 encoder, a projector that stacks 4 frames into two linears as Voxtral's does, and the Gemma 4 26B-A4B decoder (`NFKMLXGemmaLanguage`). The work is the wiring and a released-weight run. Reference: the release's remote code (transformers 5.19 to 5.22) |
| **Rumble-2-Flash** | Reson8 | 1.37 GB (1.02 GB bf16 model, 0.36 GB CTC head) | Apache-2.0 | 0.51B parameters on the Qwen3-ASR architecture, which is not shipped: an 18-layer audio encoder (896 wide) feeds a 14-layer Qwen3 decoder (1024 wide). `Qwen/Qwen3-ASR-0.6B` and `Qwen/Qwen3-ASR-1.7B` (2026-01-28, Apache-2.0, 1.88 and 4.70 GB) carry the same class under a nested config layout. Reference: transformers `Qwen3ASRForConditionalGeneration` |
| **Whistle** | Cactus Compute | 0.22 GB float safetensors; the 0.017 GB `.cact` file is the packed form its engine runs | Apache-2.0 | Seven languages, word timestamps, and speech embeddings. The card does not describe the network. `config.json` names grouped-query attention, a `hadamard` MLP, and 80 ms encoder frames. Reference: the Cactus C++ engine (cactus-compute/cactus); no PyTorch reference found |
| **Phonon-2** | Fermion Research | 0.16 GB | CC-BY-4.0 weights, Apache-2.0 code | Parakeet-TDT 0.6B v3 with its encoder linears retrained to a five-value alphabet and the other parameters stored as 6-bit tables. English only. The network is the shipped `NFKMLXParakeetNet`, and the work is a reader for the vendor's `model.fermion` container. No float weights are published. `FermionResearch/Phonon-2.5-English` (2026-10-22) is its successor in the same packing. Reference: the repo's `reference_transformers.py` over `ParakeetForTDT` |

Speech to speech:

| Model | Vendor | Download | License | Reuses or needs |
|-------|--------|----------|---------|-----------------|
| **Haru-4B** | Higurashi AI | 10.5 GB | Apache-2.0 | Full-duplex dialogue at 7.5 Hz: the user's audio latent, the model's last text token, and its last audio latent sum into one decoder position. Reuses the Qwen3.5-4B text decoder (`NFKMLXHybridLanguage`). Needs the VibeVoice acoustic tokenizer (text-to-speech priority 1, not shipped) and a 4-layer MeanFlow head that samples a 64-wide latent in one step. 9 languages. The card calls it a pretrained base model released for research. Reference: higurashi-ai/Haru (PyTorch and MLX) |
| **Sophon-Realtime 4B Flash** | Adventists AI | 13.0 GB (8.4 GB thinker, 3.9 GB talker, 0.68 GB speech tokenizer) | Apache-2.0 | Full-duplex dialogue in Chinese and English. The thinker is a Qwen3-4B decoder with a Qwen3-ASR audio encoder. The talker is a fine-tune of Qwen3-TTS 12Hz 1.7B Base (text-to-speech priority 1) with that release's speech tokenizer unchanged. Reference: the vLLM-Omni plugin in adventists-ai/sophon-realtime |
| **Sophon-Realtime 32B** (Tag, Flash, E2E) | Adventists AI | 44.6, 40.9, and 108.3 GB repos. The shared FP8 thinker is 36.3 GB, which exceeds a 32 GB machine at the published precision | Apache-2.0 | The thinker derives from Qwen3-VL 32B and carries a Qwen3-ASR audio encoder. The Tag talker derives from Fun-CosyVoice3 0.5B and the Flash talker from Qwen3-TTS 12Hz 1.7B. E2E adds a 350M talker over continuous latents. `adventists-ai/Sophon-Realtime-v1` is the family page and holds no weights |
| **caramel-1** | naklecha | 0.83 GB | Apache-2.0 | 413M parameters, trained on speech alone with no text stream. A 16-layer transformer (1024 wide) reads two streams of 8 Mimi codebooks at 12.5 Hz, and a 6-layer depth transformer (512 wide) writes the next frame. Reuses `NFKMLXMimi`. The card states that most of its speech does not make sense yet. Reference: naklecha/caramel |

Speech enhancement:

| Model | Vendor | Download | License | Reuses or needs |
|-------|--------|----------|---------|-----------------|
| **Inworld Voice Isolator v1** | Inworld | 0.26 GB offline, 0.23 GB realtime | Apache-2.0 | 48 kHz voice isolation at 64.0M and 58.2M parameters. A band-split dual-path network over the STFT: 46 bands, 4 attention blocks, and 3 Mamba blocks (state 16) that run along time and across bands, with a complex mask per band. Reuses `NFKMLXComplexSTFT`. The Mamba layer comes from `mamba-ssm`; compare it with the shipped Mamba-2 mixer before reuse. The realtime checkpoint is causal with 20 ms of look-ahead. Reference: inworld-ai/voice-isolator, plain PyTorch on the CPU and MPS |
| **VoxLock** | Arbaz Siddiqui | 0.11 GB; ONNX copies excluded | Apache-2.0 | Target-speaker extraction, a task with no shipped model: it keeps the caller's voice and removes the other voices. A 27M causal band-split RNN fine-tuned from the REAL-TSE baseline and conditioned on a WeSpeaker ECAPA-TDNN speaker embedding, with 24 ms of algorithmic latency. Reference: arbazsiddiqui/voxlock (PyTorch) |

### Priority 3 — restrictive license (lowest)

| Model | Vendor | Download | License |
|-------|--------|----------|---------|
| **LFM3-Omni-2B** (speech to speech) | Liquid AI | 4.5 GB (4.33 GB bf16 model, 0.15 GB audio tokenizer) | LFM Open License v1.0: commercial use only under USD 10M of annual revenue |
| **Quail Voice Focus** (enhancement) | ai-coustics | 0.014 GB, two `.aicmodel` files | ai-coustics model license: no extraction, conversion, or reverse engineering of the model files, which run only in the vendor SDK with a key |

Notes:

- LFM3-Omni-2B has 2.17B parameters. It takes text, images, video, and 16 kHz audio, and it answers in
  text and 24 kHz speech. Its LFM3 backbone interleaves convolution, full-attention, and
  sliding-attention layers, and no LFM layer is shipped. Reference: the release's remote code
  (`Lfm3OmniForConditionalGeneration`, transformers 5.19 development). `LiquidAI/LFM3-Audio-2B`
  (2026-09-08, 4.15 GB) is the audio-only sibling under the same license.
- Quail Voice Focus has no runnable open reference, and its license forbids converting the model files.
- The first pass came from the Hub's trending lists. A second scan of the `text-to-speech`,
  `automatic-speech-recognition`, `audio-to-audio`, and `any-to-any` lists on the survey date added
  SOV-Transcribe-1, VoxLock, and Sophon-Realtime 4B Flash.
- Creation date and checked revision of each repo:
  `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` 2026-10-07 `c1766764` (FP8 `2b6209f8` and NVFP4
  `66c6adc4`, both 2026-10-12), `salesforce-sovereign-intelligence/SOV-Transcribe-1` 2026-11-10
  `505d8fae`, `Reson8/Rumble-2-Flash` 2026-10-14 `a0c34287`, `Cactus-Compute/whistle` 2026-09-30
  `88cb00ee`, `FermionResearch/Phonon-2` 2026-09-28 `3e6ab3a8`, `higurashi-ai/Haru-4B` 2026-11-12
  `8d6e83bc`, `adventists-ai/Sophon-Realtime-4B-Flash` 2026-11-16 `8597f03b`,
  `adventists-ai/Sophon-Realtime-32B-Tag` 2026-10-29 `59a48507`, `-32B-Flash` 2026-11-07 `ccfdb988`,
  `-32B-E2E` 2026-11-08 `a340379e`, `naklecha/caramel-1` 2026-11-10 `3b1fa6db`,
  `inworld/voice-isolator` 2026-11-14 `9b0285b3`, `arbazsiddiqui/voxlock` 2026-10-11 `1df3074a`,
  `LiquidAI/LFM3-Omni-2B` 2026-10-21 `21d75123`, `ai-coustics/quail-voice-focus` 2026-10-29
  `e0f60cce`. None is gated.

## 3D asset generation candidates

Surveyed on 2026-09-30 against the Hugging Face detail endpoint (`/api/models/<repo>?blobs=true`), with
a real file fetch on each priority 1 repo. The modality is image-to-3D and text-to-3D: one image or one
prompt in, a mesh or a set of 3D Gaussians out. InferKit ships no model of this kind. Download is the
size of the weights a port needs. Nothing in this section is scheduled.

Two architecture families cover the field:

- **Feed-forward triplane reconstruction.** An image encoder feeds a transformer that emits three
  feature planes, a small MLP reads density or signed distance from them, and an iso-surface extractor
  produces the mesh. One forward pass, no sampler. TripoSR, Stable Fast 3D, and SPAR3D.
- **Latent flow over a 3D representation.** A rectified-flow transformer denoises a 3D latent that a VAE
  decodes. The latent is a sparse voxel grid in the TRELLIS family (TRELLIS, TRELLIS.2, Pixal3D, Arbor,
  SAM 3D Objects, Hi3DGen) and an unordered vector set in the other (TripoSG, Hunyuan3D, Step1X-3D).

TRELLIS is the hub. Six of the releases below are TRELLIS checkpoints or fine-tunes that load into its
networks, and TRELLIS.2 loads TRELLIS's sparse-structure decoder unchanged.

### Priority 1 — recommended

| Model | Vendor | Download | License | Reuses or needs | Revision |
|-------|--------|----------|---------|-----------------|----------|
| **TripoSR** — **SHIPPED** (`NFKMLXTripoSR`, 2026-10-28, at reference parity) | Stability AI and Tripo | 1.68 GB, one checkpoint | MIT | DINO ViT-B/16 image tokenizer, a 16-layer transformer over 3×32×32 triplane tokens with cross-attention, a transposed-convolution upsampler, a 9-layer NeRF MLP, marching cubes. Vertex colors, no UV texture. The reference runs on the CPU | `5b521936` |
| **Stable Fast 3D** — **SHIPPED** (`NFKMLXStableFast3D`, 2026-10-29, at reference parity, its mesh exact in the reference arithmetic) | Stability AI | 4.02 GB, one checkpoint; gated=auto | Stability Community (free under $1M revenue) | TripoSR's triplane lineage with a larger transformer, marching tetrahedra, material and illumination heads (the material head reads OpenCLIP features), a box-projection UV unwrapper, and a texture baker. The reference supports MPS with Metal baking kernels and runs in about 6 GB | `f0c9a8ff` |
| **SPAR3D** | Stability AI | 7.33 GB, one checkpoint; gated=auto | Stability Community | Stable Fast 3D conditioned on a point cloud that a point-diffusion stage samples from the image. The point cloud is editable before meshing | `5699918c` |
| **TRELLIS image-large** — **SHIPPED** (`NFKMLXTrellisFactory`, 2026-11-11, at reference parity, mesh and Gaussians) | Microsoft | 3.3 GB repo; 2.66 GB for the mesh path, plus DINOv2 ViT-L/14 with registers (1.22 GB, Apache-2.0) | MIT | Stage 1: a 24-block flow transformer over a dense 16³ latent, decoded by a Conv3d VAE to a 64³ occupancy grid. Stage 2: a 24-block flow transformer over the occupied voxels with sparse-convolution input and output blocks. Decoders: sparse Swin transformers to a mesh (FlexiCubes), to 3D Gaussians, and to a radiance field. 25 Euler steps a stage | `25e0d31f` |
| **TRELLIS text** (base, large, xlarge) — **SHIPPED** (with the image release, 2026-11-11) | Microsoft | 0.70, 2.28, 4.13 GB | MIT | The image model's networks conditioned on the shipped CLIP ViT-L text encoder | `f8e8cf00`, `4aad9f4a`, `e0b00432` |
| **TRELLIS.2-4B** | Microsoft | 16.24 GB repo; 9.8 GB for the 512³ path, plus DINOv3 ViT-L/16 (1.21 GB; gated=manual, DINOv3 License) | MIT | Three 1.3B flow transformers (30 blocks, width 1536, rotary position): sparse structure, shape, and texture conditioned on shape. Sparse ConvNeXt VAE decoders emit a dual-grid mesh and per-voxel PBR attributes. Loads TRELLIS's sparse-structure decoder. 12 steps a stage. The release's background remover is RMBG-2.0 (CC-BY-NC); the shipped BiRefNet replaces it | `af44b45f` |
| **TripoSG** — **SHIPPED** (`NFKMLXTripoSGFactory`, 2026-12-03, at reference parity, with TripoSG-scribble) | VAST | 7.95 GB (5.76 GB transformer, 0.97 GB VAE, 1.22 GB DINOv2 ViT-L) | MIT | A 21-layer, width-2048 rectified-flow transformer over 2048 vector-set latents of 64 channels. The VAE decoder answers signed-distance queries by cross-attention and marching cubes extracts the surface. Geometry only. `diffusers` layout | `2c1c516d` |

### Priority 2 — potential

| Model | Vendor | Download | License | Reuses or needs |
|-------|--------|----------|---------|-----------------|
| **Pixal3D** | Tencent ARC | 46.05 GB repo; 5.4–5.5 GB a stage, single-view and multi-view sets | MIT | TRELLIS.2's networks with pixel-aligned projection conditioning and view-aligned latents; DINOv3 |
| **Arbor** | Stability AI | 0.63 GB denoiser, plus TRELLIS text weights and the TRELLIS mesh decoder | Stability Community | Text-to-3D under hull, avoidance, and touch constraint meshes. A TRELLIS text fine-tune with a constraint encoder |
| **SAM 3D Objects** | Meta | 13.17 GB; gated=manual | `other` on the card; the MLX conversion's card names the SAM License | TRELLIS's two stages conditioned on a MoGe point map; reconstructs an object from a masked photograph |
| **Hi3DGen** (`Stable-X/trellis-normal-v0-1`) — **SHIPPED** (`NFKMLXHi3DGenFactory`, 2026-11-20, at reference parity, with StableNormal-turbo as `NFKMLXStableNormal`) | Stable-X | 2.65 GB, plus StableNormal-turbo (`Stable-X/yoso-normal-v1-8-1`, about 2.6 GB at float16, Apache-2.0), DINOv2 ViT-L/14 with registers, and BiRefNet | MIT | TRELLIS conditioned on a normal map that StableNormal-turbo estimates in one step; marching cubes extracts the mesh | `fdfac1d0` |
| **Step1X-3D** | StepFun | 19.64 GB repo; 7.25 GB for geometry | Apache-2.0 | A vector-set VAE and a 1.3B flow transformer for geometry; an SDXL-based multi-view model for texture |
| **MIDI-3D** | VAST | 5.07 GB | Apache-2.0 | TripoSG extended to several objects in one scene |
| **Direct3D-S2** | DreamTech | 8.51 GB | MIT | A sparse signed-distance VAE with spatial sparse attention, up to 1024³ |
| **InstantMesh** | Tencent ARC | 7.27 GB repo | Apache-2.0 | A triplane reconstruction model over six generated views. The view generator is Zero123++ v1.2, whose card declares no license |
| **LGM** | ashawkey | 0.83 GB fp16 | MIT | A U-Net from four views to 3D Gaussians; needs a multi-view diffusion model in front |
| **Shap-E** | OpenAI | 4.9 GB repo; 1.33 GB fp16 | MIT | A 2023 latent diffusion over implicit-function weights, text- or image-conditioned through CLIP. The one candidate with an HF `diffusers` pipeline as its reference |
| **Cube 3D v0.5, CubePart** | Roblox | 8.28 GB, 9.90 GB | OpenRAIL on the card | A shape tokenizer and an autoregressive text-to-shape transformer |
| **UltraShape** | infinith | 8.02 GB | Apache-2.0 on the card | A geometry refiner. Its 7.37 GB checkpoint matches the Hunyuan3D-2.1 shape transformer's size, so confirm its provenance before treating the Apache-2.0 declaration as the whole license |

### Priority 3 — restrictive license (lowest)

| Model | Vendor | Download | License |
|-------|--------|----------|---------|
| **Hunyuan3D-2.1** | Tencent | 14.91 GB (8.0 GB shape, 6.9 GB PBR paint) | Tencent Hunyuan Community |
| **Hunyuan3D-2, 2mini, 2mv, Omni** | Tencent | 74.89, 25.26, 29.58, 25.73 GB repos | Tencent Hunyuan Community |
| **Hunyuan3D-Part** | Tencent | 9.5 GB | undeclared on the card |
| **Stable Zero123** | Stability AI | 17.17 GB | Stability non-commercial community |
| **SV3D** | Stability AI | 18.74 GB; gated=auto | Stability SV3D non-commercial community |
| **Stable Virtual Camera** | Stability AI | 10.11 GB; gated=auto | Stability non-commercial |
| **SHARP** | Apple | 2.81 GB | Apple ML research (`apple-amlr`) |
| **ShapeR** | Meta | 4.18 GB | CC-BY-NC-4.0 |
| **Large Sparse Reconstruction Model** | Meta | 14.41 GB; gated=manual | CC-BY-NC-4.0 |
| **VGGT-1B** | Meta | 10.05 GB | CC-BY-NC-4.0; the commercial copy is gated=manual under its own acceptable-use license |
| **OpenLRM 1.1** | 3DTopia | 2.08 GB (mix-base) | CC-BY-NC-4.0 |
| **PartPacker** | NVIDIA | 3.18 GB | NVIDIA non-commercial |
| **LLaMA-Mesh** | NVIDIA research | 16.07 GB | Llama 3.1 Community |
| **CraftsMan3D** | CraftsMan3D | 4.99 GB | CreativeML OpenRAIL-M |

Stability's SV4D and SV4D 2.0 (Stability Community) are multi-view video synthesis and emit no mesh.
`openai/point-e`, `craftsman3d/craftsman-DoraVAE`, `ILSparkle/Sparc3D`, and `VAST-AI/MV-Adapter`
returned 401 on 2026-09-30.

### Access on 2026-09-30

- TripoSR, TRELLIS, TRELLIS.2, TripoSG, Pixal3D, and Arbor serve their files without a token.
- The project's account has accepted the Stable Fast 3D and SPAR3D gates.
- DINOv3 ViT-L/16 and SAM 3D Objects return 403. Each gate is manual and Meta reviews the request.
  TRELLIS.2 and Pixal3D cannot run without DINOv3.

### What the modality needs

No 3D output type exists in the core, and no shipped model extracts a surface. The new work that is
shared across candidates:

- **Core value types.** A mesh (positions, normals, triangle indices, vertex colors, texture
  coordinates, PBR texture images) and a Gaussian set, with request and result keys, as `NFKMIDISequence`
  preceded the transcription models. ModelIO writes USD, OBJ, PLY, and STL with no third-party
  dependency. GLB needs an in-house writer.
- **Iso-surface extraction.** Marching cubes (TripoSR, TripoSG), marching tetrahedra (Stable Fast 3D),
  FlexiCubes (TRELLIS), and the flexible dual grid (TRELLIS.2). Each runs on the CPU and is
  deterministic.
- **Sparse voxel tensors.** A coordinate list with features, a submanifold sparse convolution, and sparse
  down- and up-sampling. The convolution is a neighbor table built on the CPU and a gather, the form the
  shipped deformable convolution uses. Token count varies per sample.
- **UV unwrapping and texture baking.** The references call xatlas, nvdiffrast, and cumesh. The core
  takes no third-party dependency, so both steps are written in-house. Stable Fast 3D's box-projection
  unwrapper and its Metal baking kernels are the closest model. A first release can emit vertex colors.
- **Encoders.** DINO ViT-B/16 and DINOv3 ViT-L/16 are new. DINOv2 ships inside Depth Anything and
  RF-DETR; the with-registers ViT-L/14 checkpoint needs confirming against that implementation. CLIP
  ViT-L and BiRefNet ship.

Reference availability on this machine:

- TripoSR runs on the CPU. Stable Fast 3D and SPAR3D run on the CPU and on MPS.
- TRELLIS depends on spconv, flash-attn or xformers, kaolin, nvdiffrast, and diffoctreerast. TRELLIS.2
  depends on flash-attn, flex_gemm, o_voxel, nvdiffrast, and cumesh. All are CUDA builds. A community
  port (`shivampkumar/trellis-mac`) replaces the attention, the sparse convolution, and the hash map with
  plain PyTorch and runs TRELLIS.2 at 512³ on a 24 GB M4 Pro in about 3.5 minutes at an 18 GB peak, with
  vertex colors and no baked texture. A parity oracle for the networks needs the same substitutions.
- TripoSG documents CUDA only. Its `diffusers` layout and scikit-image dependency suggest a CPU path;
  confirm before starting.
- Parity is measured at the network seams (triplanes, latents, density or distance grids). The extracted
  mesh is compared after the seams match.

Customization: TRELLIS publishes its training code under MIT, so its fine-tune objective can be measured
against a reference. TripoSR, Stable Fast 3D, SPAR3D, and TripoSG publish inference code only, so each
entry either derives the objective from the paper or rules the path out in writing.

### Order

1. **TripoSR.** Shipped: `NFKMLXTripoSR`, with the core `NFKMesh`, marching cubes, and the OBJ, PLY, and
   GLB writers every later port uses.
2. **Stable Fast 3D.** Shipped: `NFKMLXStableFast3D`, with the core `NFKMeshMaterial`, the tetrahedral
   grid, the box unwrapper, the texture baker, and a CPU path in the reference's own float32 arithmetic.
3. **TRELLIS image-large and text.** The sparse-voxel infrastructure and the first generative 3D model,
   with Gaussian and mesh outputs.
4. **TRELLIS.2-4B**, once DINOv3 access is granted. The strongest open model at the survey date, and the
   base of Pixal3D.
5. **TripoSG.** Shipped: `NFKMLXTripoSGFactory`, with TripoSG-scribble, the core's mesh simplification, and
   the vector-set representation Step1X-3D, MIDI-3D, and Hunyuan3D share.

## Novel but license-blocked

Architecturally attractive, but the weight license blocks a redistributable, commercial toolkit. Worth
porting only if research-only or attribution-bound use is acceptable, and only after confirming the
exact license on the specific checkpoint.

- **Apple Depth Pro, FastVLM, MobileCLIP2, AIMv2.** Apple ML research licenses. Reports on Depth Pro
  conflict: one reads its license as research-only, another as permitting most commercial use with
  attribution. The Apple license files differ across repositories (`ml-depth-pro` versus `ml-fastvlm`
  and `ml-mobileclip`), so Depth Pro may be more usable than the others. Confirm the exact `LICENSE` on
  the checkpoint before committing. Depth Pro reuses the DINOv2 encoder already ported for Depth
  Anything.
- **Meta MusicGen, AudioGen, CoTracker3, Sapiens, SeamlessM4T, and EnCodec weights.** CC-BY-NC. EnCodec's
  code is MIT but its weights are non-commercial, so it is not the permissive near-freebie it appears to
  be next to DAC and SNAC. MusicGen adds the codebook delay-pattern interleaving the Music 3 notes
  observe is absent there.
- **NVIDIA Sortformer diarization.** CC-BY-NC. It is the runnable open alternative to the gated pyannote
  diarizer the roadmap is blocked on.
- **Flux [dev], Kontext [dev], Flux.2 [dev].** FLUX Non-Commercial. Only Flux.1 [schnell] and
  Flux.2 [klein] 4B are Apache-2.0.
- **Cohere Command-A, Aya-Vision.** CC-BY-NC, and both reduce to a covered decoder plus a SigLIP tower.
- **The MiniMax H3 family** (checked 2026-11-06). Every release is under the MiniMax H3 Community
  License, which grants nothing in its Excluded Territories: the European Union, the United Kingdom,
  the Republic of Korea, and the United States. None is gated. The releases share one 33.12B
  transformer (`MiniMaxH3Transformer3DModel`, diffusers 0.42 dev: 50 layers plus 2 refiner layers,
  5376 wide, 56 heads, patch 1×2×2, an audio input), 66.28 GB in bf16.
  - `MiniMaxAI/MiniMax-H3` (2026-07-28, 498.5 GB): text and image to video with audio.
  - `PrunaAI/P-H3-Image` (2026-10-27, 99.9 GB): text to image and editing from 1 to 8 images.
    Besides the transformer it carries an 8.9 GB text encoder, an 18.8 GB prompt upsampler, and a
    5.6 GB autoencoder. Pruna's card gives about 21 GB of memory at 4 bits for an 8 MP image, so a
    quantized transformer is the one H3 member that fits a 32 GB machine.
  - `Pika-Labs/Pika-H3-Flex` (2026-10-29, 219.9 GB): a post-training of MiniMax-H3, carrying two
    transformers (`transformer`, `transformer_ref`), a 66.7 GB text encoder, a video and an audio
    autoencoder, and first/last-frame and reference adapters. `Pika-Labs/Pika-H3-Flex-Turbo-LoRA`
    holds 2-, 4-, and 8-step distillation adapters. The open release covers 480p and 768p; higher
    resolutions stay on Pika's API.
  - `MiniMaxAI/MiniMax-H3-Image` (2026-11-03, 204.0 GB; checked 2026-11-18): MiniMax's own text to
    image and editing release, the H3 transformer without the audio layers, in two layouts of the
    same 66.3 GB weights beside a 66.7 GB text encoder and a 2.3 GB autoencoder.
    `MiniMaxAI/MiniMax-H3-Image-PE` (2026-11-08, 17.9 GB) is its prompt expander, a quantized
    `Qwen/Qwen3.8-27B`. Both are under the MiniMax H3 Image Community License, which keeps the
    Excluded Territories and asks for written authorization above 1M USD of annual revenue or for
    any hosted service.

## Vendor verdicts

- **Intel: not worth pursuing.** Its open catalog is fine-tunes, quantization recipes, and the OpenVINO
  runtime. Its only distinct-looking models are LDM3D (a 6-channel `conv_in`/`conv_out` change on Stable
  Diffusion, already ported) and Intel DPT (the MiDaS DPT head, already covered by Depth Anything). No
  Intel port would add a genuinely new architecture.
- **NVIDIA, Meta, Microsoft** each contribute strong candidates across audio, vision, and unified
  models. Meta's most compelling picks below V-JEPA 2 and the Wav2Vec2 family carry non-commercial
  licenses.
- **Mistral, IBM, Stability, Black Forest Labs, Kyutai, Amazon, ByteDance** contribute the SSM track,
  the MMDiT track, the transformer-in-codec, and the time-series modality.

## Connections to existing work

Several candidates extend a family the toolkit already has or fill a gap the roadmap names:

- **Mimi and EnCodec** extend the DAC and SNAC codec family.
- **BigVGAN v2** joins the HiFi-GAN and iSTFTNet vocoder family.
- **Canary-1B-v2** reuses the Parakeet FastConformer encoder.
- **Sortformer diarization** and **Microsoft WavLM** both address the blocked pyannote diarization gap.
  WavLM (MIT) is the backbone pyannote uses and is a possible permissive route into it.
- **Flux.1 [schnell]** and the **SD 3.5 MMDiT** build on the already-ported Flux and SD VAEs.
- **Chronos-Bolt** and **TimesFM 2.5** reuse the T5 encoder-decoder.

## Recommendation

Three candidates are the cleanest near-term wins:

- **BigVGAN v2** — a self-contained MIT vocoder that slots into the existing loader.
- **Chronos-Bolt** — a new modality at near-zero architectural cost over the covered T5.
- **Mimi** — a novel codec with an official MLX reference for parity.

**Flux.1 [schnell]** is the flagship MMDiT port that completes a generation family the toolkit
half-owns. The **Mamba-2 SSM track** is the high-leverage strategic bet, with Codestral-Mamba first as
the pure-SSM testbed, then Granite 4.0-H and Nemotron Nano 2. Its one cost is a selective-scan
implementation in MLX.
