# Agent reference

Auxiliary maintainer notes behind `AGENTS.md` / `CLAUDE.md` (one document, two names). Those two files
carry only the rules and the entry points; everything else that agents accumulated while building the
toolkit lives here, one file per subject. A new note goes into the file for its subject, or into a new
file listed here, never back into `AGENTS.md` / `CLAUDE.md`. The Documentation Style rules in
`CLAUDE.md` apply to these files.

## Repository

- [build-and-verification.md](build-and-verification.md) — every build and test command, and the full
  pre-commit check with the reasons behind each step (tvOS through the SDK, the analyzer's fresh
  derived data, the MLX Metal library under `swift test`, one testable per scheme).
- [project-structure.md](project-structure.md) — the full repository tree with per-directory notes,
  including the `Tools/*-to-safetensors` converters and the workspace rules.
- [distribution-and-packaging.md](distribution-and-packaging.md) — SwiftPM and CocoaPods distribution,
  the version's three locations, and the core and MLX XCFramework builds.
- [documentation-docc.md](documentation-docc.md) — the DocC catalogs and why the core needs a
  `clang -extract-api` symbol graph.
- [mlx-parity-checklist.md](mlx-parity-checklist.md) — every listing to update when an InferKitMLX
  model reaches reference parity, and the house style each listing keeps.

## Core

- [apple-framework-backends.md](apple-framework-backends.md) — the core's Vision, VideoToolbox,
  Speech, speech-synthesis, SoundAnalysis, and NaturalLanguage engines, and the InferKitAppleSwift
  backends: the coordinate flip, the pixel formats and scale factors the frame processors take, and
  what each engine leaves out.
- [core-runtime-notes.md](core-runtime-notes.md) — value-type accessors, the tokenizer class cluster,
  grammar-constrained sampling, dynamic backend discovery, the model catalog, the Hugging Face hub
  cache policy, and the serving identity with certificate pinning (keychain prompt measurements included).
- [remote-providers.md](remote-providers.md) — the provider presets, the shared transport, model
  catalogs, local runners, streaming, tools, structured output, media in and out, typed decisions, the
  probes that verified each endpoint, and `NFKInferenceServer` with its catalog models, presets, and
  aliases.
- [remote-provider-capabilities.md](remote-provider-capabilities.md) — every inference mode each
  preset serves, set against the backend that reaches it, and the build order for the gaps.
- [coreml-compute-plan.md](coreml-compute-plan.md) — `NFKComputePlan` and what was measured about
  where Core ML places a language model.
- [hardware-and-model-sizing.md](hardware-and-model-sizing.md) — `NFKHardwareProfile`, the memory
  ceilings, and the measured-bandwidth model sizing in the MLX companion.
- [model-resolver.md](model-resolver.md) — resolving a Hugging Face repository to a route: a shipped
  variant or a shipped family's loader (phase 1, implemented), and Core ML, a local server, or a
  conversion hint (planned); the resolution step by step, the InferKitMLX judgment, the host
  requirements, the developer's decisions, and the loader gaps the judgment refuses.
- [plugins.md](plugins.md) — the plugin system: the package layout and the `InferKitC` target, the
  host's signing, the measurements behind the design, and the protocol (transport, hand-off, framing,
  messages, attachments, shared memory, versioning, errors).

## InferKitMLX

- [mlx-companion.md](mlx-companion.md) — the package, the bring-your-own backend seams, the `@objc`
  factories, registry, hub, and runtime wrappers.
- [mlx-runtime-gotchas.md](mlx-runtime-gotchas.md) — the mlx-swift hazards measured here (the Metal
  library, `Pool` padding, numeric keys, duplicate keys, subnormals, cache clearing, shape checks).
- [mlx-weights-and-formats.md](mlx-weights-and-formats.md) — runtime quantization, the release
  reader, and the native GGUF and PyTorch checkpoint readers.
- [mlx-training.md](mlx-training.md) — the trainer, training data, LoRA, and the fine-tuning recipes;
  the "Customization is part of parity" rule (levels, minimum shipped set, tests, measured gaps).
- [mlx-customization-ledger.md](mlx-customization-ledger.md) — every model's customization outcome,
  level, and reachability, with the reference file that decides each unsettled row. Read a model's
  row before picking it up; update it when a recipe ships.
- [looped-depth.md](looped-depth.md) — looped (recurrent) depth: the natively looped releases, the
  retrofit route, the shared loop-count runtime design, and the per-modality recommendations.
  [looped-depth-features.md](looped-depth-features.md) is the clean-room concept specification of
  `jasontitus/loopedqwen`, the only input taken from that repository, and
  [looped-depth-adapter-layout.md](looped-depth-adapter-layout.md) holds the interface facts of its
  published Qwen3.8-27B bridge.

### Model classes

- [mlx-models-diffusion.md](mlx-models-diffusion.md) — the diffusion backend and schedulers, Stable
  Diffusion networks and pipelines, Marigold, the ×4 upscaler, IP-Adapter, TAESD.
- [mlx-models-dit-generation.md](mlx-models-dit-generation.md) — LTX-Video, Z-Image, SANA, Wan, SD3,
  FLUX, their samplers and text encoders, and the SD3 and FLUX ControlNets.
- [mlx-models-image-restoration.md](mlx-models-image-restoration.md) — Real-ESRGAN, NAFNet, LaMa,
  SwinIR, style transfer, Zero-DCE, the colorizers, CodeFormer.
- [mlx-models-depth-segmentation-matting.md](mlx-models-depth-segmentation-matting.md) — Depth
  Anything V2 and 3, U²-Net, SAM and SAM 2, MODNet, RVM, SegFormer, DeepLab, BiSeNet, the ResNet
  backbone.
- [mlx-models-detection-pose.md](mlx-models-detection-pose.md) — YOLOv8, RT-DETR, RF-DETR, RetinaFace,
  SimpleBaseline pose.
- [mlx-models-video.md](mlx-models-video.md) — RIFE, RAFT, the video backend and file layer, BasicVSR.
- [mlx-models-embeddings-retrieval.md](mlx-models-embeddings-retrieval.md) — CLIP, SigLIP 2,
  Qwen3-Embedding, EmbeddingGemma, the ModernBERT reranker.
- [mlx-models-language.md](mlx-models-language.md) — the dense decoder and its generation runtime
  (cache, quantized cache, speculative decoding, mixtures of experts, constrained decoding), the hybrid
  decoder, Qwen4-Exp, DeepSeek V4, rotary scaling, the Jinja chat-template renderer.
- [mlx-models-gemma.md](mlx-models-gemma.md) — Gemma 2, Gemma 3, Gemma 3n, and the Gemma 4 text,
  vision, audio, and fusion stack.
- [mlx-models-vision-language.md](mlx-models-vision-language.md) — SmolVLM2 and Qwen3-VL.
- [mlx-models-translation.md](mlx-models-translation.md) — OPUS-MT (Marian), M2M-100 and SMaLL-100,
  MADLAD-400; the SentencePiece reader, the BART-family and T5 encoder-decoders, greedy and beam decoding.
- [mlx-models-speech-recognition.md](mlx-models-speech-recognition.md) — Whisper, Parakeet, MarbleNet
  and Silero VAD, PANNs audio tagging.
- [mlx-models-text-to-speech.md](mlx-models-text-to-speech.md) — Chatterbox, the phonemizers,
  FastSpeech2 + HiFi-GAN, Kokoro.
- [mlx-models-source-separation.md](mlx-models-source-separation.md) — Demucs v2 and v4, Conv-TasNet,
  the Demucs denoiser.
- [mlx-models-speech-restoration.md](mlx-models-speech-restoration.md) — the shared STFT primitives and
  the fifteen restoration models from MP-SENet to Apollo.
- [mlx-models-audio-codecs-music.md](mlx-models-audio-codecs-music.md) — DAC, SNAC, MiniMax Music 3.
- [mlx-models-music-transcription-structure.md](mlx-models-music-transcription-structure.md) — the
  audio → MIDI and music-structure survey, the core MIDI and beat value types, Basic Pitch,
  All-In-One, and the build order behind them.
- [mlx-models-3d-reconstruction.md](mlx-models-3d-reconstruction.md) — the core mesh and material value
  types and `NFKGaussianSplats`, TripoSR (the first image → 3D model), Stable Fast 3D (the first textured
  one), and TRELLIS (the first generator: image or prompt → mesh and Gaussians, with FlexiCubes).

## InferKitFoundationModels

- [foundation-models-companion.md](foundation-models-companion.md) — the Foundation Models backend,
  tools, structured output, and the provider bridge.
- [xcode27-foundation-models-and-neural-accelerators.md](xcode27-foundation-models-and-neural-accelerators.md)
  — the 2026-09-16 audit against the macOS 27 SDK: every Foundation Models 27 API and its
  availability, the ordered companion work, the Apple frameworks that overlap the toolkit, Core ML's
  unadopted hints, and the M5 / M6 neural-accelerator gate in the pinned mlx core.
