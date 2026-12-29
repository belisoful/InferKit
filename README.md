# InferKit

A small, cross-platform (macOS / iOS / tvOS) inference toolkit for Objective-C, usable from Swift.

One protocol — `NFKInferenceBackend` — covers every engine, so the same request and result types drive
a Core ML model, an OpenAI-compatible or Anthropic endpoint (hosted, or a local runner such as Ollama),
Apple's on-device Foundation Models, or an MLX model.
There is no host-framework dependency, so any Metal or Apple app can use it.

```objc
id<NFKInferenceBackend> backend = [NFKRemoteBackend backendWithEndpointURL:endpoint];
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Explain diffraction in one sentence." }];
NSString *answer = [backend runInferenceForRequest:request error:&error].text;
```

Swapping engines means swapping the first line. Inference is synchronous and multi-second, so run it
off the main thread — or submit it as a job for progress and cancellation:

```objc
NFKInferenceJob *job = NFKInferenceSubmit(backend, request, NULL);
job.completionHandler = ^(NFKInferenceJob *done) { NSLog(@"%@", done.result.text); };
```

## Install

```swift
.package(url: "https://github.com/belisoful/InferKit.git", from: "0.3.1")
```

or `pod 'InferKit'`. The optional MLX, Foundation Models, and Apple Swift-only companions are separate
packages in this repository — see **[Installation](Docs/installation.md)** for those and for the CocoaPods details.

## What's in it

- **`NFKInferenceBackend`** — the swappable-engine protocol; `NFKInferenceRequest` and
  `NFKInferenceResult` carry named inputs, parameters, and outputs; `NFKInferenceJob` runs one
  asynchronously with progress and cancellation.
- **Backends**, on Apple frameworks alone: a passthrough mock, in-process Core ML for images and
  tensors, an on-device Core ML language-model runner, OpenAI-compatible and Anthropic chat clients
  that stream, cancel, call tools, return structured output, and take images, audio, documents, and
  video beside the prompt, remote embeddings / speech / image generation / transcription / video
  generation / reranking / moderation clients, a typed-decision client for TypeSafe's Jev, and a
  submit-poll-fetch base for job-style services.
- **Apple-framework engines** — Vision, VideoToolbox, Speech, SoundAnalysis, AVFoundation's voices, and
  NaturalLanguage, each behind the same protocol with no weights to ship.
- **Remote providers** — `NFKRemoteProvider` names seventeen services (OpenAI, Anthropic, xAI, Gemini,
  Groq, Mistral, DeepSeek, Together, OpenRouter, TypeSafe, OpenCode Zen and Go, the local runners
  Ollama, LM Studio, llama.cpp, and vLLM, and an InferKit server), routes each model on a gateway to
  its maker's protocol, lists each one's models from the server rather than a constant, probes the local ports to
  find which runner is actually up so calling code names none, and reaches a local runner's native
  API — what is installed and loaded, and Ollama's pull and delete.
- **Serving** — `NFKInferenceServer` hosts any backend for other machines on the network. It answers
  the OpenAI-compatible routes (chat with streaming, embeddings, transcription, speech, images, the
  model list) and a native route that carries a whole request, so a hosted depth, detection, or
  restoration model is reachable too. Clients find it by address or over Bonjour, and a client on
  another machine presents a key unless the host turns that off. A status route reports each model's
  load and what its backend loaded, and the machine's thermal, memory, and processor state.
  `NFKBalancedBackend` spreads a model over several servers by expected wait and fails over a request
  that never started.
- **Subsystems** — RGBA ↔ planar tensor conversion, an `MLMultiArray` bridge, image and video coding
  (`NFKImageCoding`, `NFKVideoSampling`), a tokenizer (BPE / CLIP / WordPiece / Unigram), a Core ML
  compute-plan reader, a hardware profile, and a Hugging Face download and cache layer.
- **Runtime discovery** — `NFKDynamicBackend` activates an optional engine only when it is linked,
  resolving it by name, so the core never references it.

A consumer brings a heavier runtime (MLX, a C or Rust engine) by adopting `NFKInferenceBackend`. Three
companion packages build on the core: **InferKitMLX** (60-plus models across image, video, audio, and
language — text-to-image with Stable Diffusion (1.x–3.5), FLUX.1, FLUX.2, FLUX 3 Image Klein, Z-Image, SANA, and Qwen-Image 2.1, text-to-video with LTX-Video, LTX-2, and Wan,
on-device language models (Qwen3, Qwen3.5, Qwen3.8-Flash-Next, Gemma 3, Gemma 3n, Gemma 4, DeepSeek V4 and V4.1, Codestral-Mamba, Granite 4.0-H, Nemotron Nano 2 and Nemotron 3 Nano, and any dense GGUF), text embeddings
and reranking, vision-language, speech recognition and synthesis, neural audio codecs, and MiniMax
Music 3 text-to-music — each validated numerically against its reference implementation),
**InferKitFoundationModels** (Apple's on-device model, with tool calling and structured output), and
**InferKitAppleSwift** (Apple's Swift-only speech, document, lens-smudge, and translation APIs, wrapped
so Objective-C reaches them).

## Models (InferKitMLX)

Every row links to its class, configuration, and factory in the [model index](Docs/model-index.md);
the measured parity of each is in [model parity](Docs/model-parity.md).

- **[Image → image](Docs/model-index.md#image-to-image)** — Real-ESRGAN (RRDBNet and compact), SwinIR (every released SR checkpoint), HAT, NAFNet (all five), Zero-DCE and Zero-DCE++, fast style transfer, AdaIN, colorizers (ECCV-16, SIGGRAPH-17, DDColor), LaMa, CodeFormer, TAESD, SD inpainting
- **[Image → map](Docs/model-index.md#image-to-map)** — Depth Anything V2, Depth Anything 3 (depth, rays, camera), Marigold, StableNormal-turbo (surface normals), SegFormer, DeepLabV3, BiSeNet V1 / V2
- **[Image → 3D](Docs/model-index.md#image-to-3d)** — TripoSR (one image to a vertex-colored mesh, written as OBJ, PLY, or GLB), Stable Fast 3D (one image to a UV-textured mesh with a PBR material, written as GLB), SPAR3D (one image to a point cloud, then to a UV-textured mesh with a PBR material and an environment map; an edited point cloud reshapes it), TRELLIS (one image or a prompt to a vertex-colored mesh and 3D Gaussians, written as GLB and a splatting PLY), Hi3DGen (one image to a normal map, then to a vertex-colored mesh), TripoSG (one image, or a scribble and a prompt, to a mesh), MIDI-3D (one image and its segmentation to a mesh per object, in one scene)
- **[Matting & faces](Docs/model-index.md#matting-segmentation-and-faces)** — U²-Net, IS-Net, BiRefNet, Robust Video Matting (MobileNetV3 / ResNet-50), MODNet, SAM (ViT-B/L/H), SAM 2 and SAM 2.1 (all four Hiera sizes, video tracking), SAM 3 / 3.1 (text-prompted instance segmentation), RetinaFace, face alignment
- **[Detection & pose](Docs/model-index.md#detection-and-pose)** — YOLOv8 (n–x), YOLOv9 / v10 / 11 / v12 / 26 (every released size), RT-DETR and RT-DETRv2 (r18–r101), RF-DETR (nano–large), RF-DETR segmentation (all seven released sizes, instance masks), Table Transformer (Microsoft, table detection and structure recognition), Grounding DINO (tiny, base; open-vocabulary), grounded segmentation (Grounding DINO + SAM, MIDI-3D's label map), SimpleBaseline pose, ViTPose (base-simple, base)
- **[Embeddings & vision-language](Docs/model-index.md#embeddings-reranking-and-vision-language)** — CLIP (ViT-B/32, B/16, L/14, L/14@336, and MetaCLIP weights), SigLIP 2 (all fourteen fixed-resolution sizes), Qwen3-Embedding, EmbeddingGemma, ModernBERT reranker, Laya (typed decisions: the open Jev, three variants), open-jev-deberta and Open-Jev 2B / 9B / 27B (community typed-decision reproductions), pplx-decider v1.2 (Flash and 27B, typed decisions in one pass), Qwen3-VL-Embedding and Qwen3-VL-Reranker (2B, text + image), SmolVLM2 (256M, 500M, 2.2B), Gemma 3 (4B, image + text), ShieldGemma 2 (image safety policies), Gemma 3n (image + audio + text), Qwen3-VL, Pixtral 12B (Mistral, vision + text), Florence-2 (Microsoft, unified vision: detection, region captioning, grounding), TrOCR (Microsoft, handwriting-line reader), Sa2VA (ByteDance, segmentation VLM: referring segmentation through SAM 2), Phi-4-multimodal (Microsoft, image + speech + text in one decoder), BAGEL-7B-MoT (ByteDance, answers about images and generates and edits them), Gemma 4 vision / audio
- **[Time series](Docs/model-index.md#embeddings-reranking-and-vision-language)** — Chronos-Bolt (Amazon, patched-T5 quantile forecasting), TimesFM 2.5 (Google, decoder-only patched forecasting)
- **[Language models](Docs/model-index.md#language-models)** — Qwen3 (dense, MoE), Qwen2-MoE, Mixtral, gpt-oss (MXFP4), GGUF, Qwen3.5 / 3.8, Qwen3.8-Flash-Next, Gemma 3 (270M to 27B: instruction-tuned, pretrained, and quantization-aware; FunctionGemma), T5Gemma 2 (encoder-decoder, image + text), Gemma 3n (E2B, E4B), Gemma 4 (E2B, E4B, 26B-A4B, 12B), MedGemma 2 (E4B, 26B-A4B), Gemma 2, DeepSeek V4 / V4.1, Codestral-Mamba (Mamba-2 SSM), Granite 4.0-H (hybrid Mamba/attention, dense and MoE), Nemotron Nano 2 (hybrid Mamba/attention/MLP), Nemotron 3 Nano 4B, T5 / umT5, chat templates, constrained decoding
- **[Translation](Docs/model-index.md#translation)** — OPUS-MT (Marian, any Helsinki-NLP pair), M2M-100 (418M, 1.2B) and SMaLL-100, NLLB-200 (600M to 3.3B), MADLAD-400 3B-MT (T5, 400+ languages), TranslateGemma (4B / 12B / 27B, Gemma 3 with the translation template), Seed-X (PPO and Instruct 7B, Mistral, 28 languages), HY-MT1.5 and Hy-MT2 (1.8B and 7B, Hunyuan, 38 languages; Hy-MT2 30B-A3B, a mixture of experts), Hunyuan-MT 7B and Hunyuan-MT-Chimera 7B (fuses candidate translations)
- **[Video](Docs/model-index.md#video)** — RIFE HDv3 / v4, RAFT, BasicVSR, SD ×4 upscaler, V-JEPA 2 (Meta, self-supervised video feature extraction), Cosmos Tokenizer (NVIDIA, image and causal video tokenizers: continuous latents or discrete tokens, and back), the clip backend
- **[Audio](Docs/model-index.md#audio)** — Whisper (every size, tiny–large-v3-turbo), Parakeet-TDT, Nemotron ASR Streaming (cache-aware streaming FastConformer-RNNT), Granite Speech 3.3-2b (speech LLM: Conformer + Q-former + Granite decoder), Voxtral-Mini 3B (speech LLM: Whisper encoder + Llama decoder), Canary-1B-v2 (multitask ASR/translation: FastConformer encoder + attention encoder-decoder), Wav2Vec2 and HuBERT (every size, CTC transcription and speech features), W2V-BERT 2.0, Demucs v2 / HT Demucs, speech denoiser, MP-SENet, GTCRN, SGMSE+, StoRM, MossFormer2 SE / SR, DeepFilterNet3, VoiceRestore, Resemble Enhance, MetricGAN+, CMGAN, FRCRN, NU-Wave 2, Apollo, Conv-TasNet, MarbleNet and Silero VAD, PANNs tagger, DAC, SNAC (24 kHz speech, 32 / 44.1 kHz music), BigVGAN v2 vocoder, Mimi codec, Basic Pitch, hFT-Transformer and MuScriptor (audio to MIDI), All-In-One (beats, downbeats, tempo, sections)
- **[Speech & music](Docs/model-index.md#text-to-speech-and-music)** — FastSpeech2 + HiFi-GAN voice, Kokoro-82M, Chatterbox voice cloning, Qwen3-TTS (cloned, named, and described voices), phonemizers, MiniMax Music 3, Stable Audio Open
- [Text → image & video](Docs/model-index.md#text-to-image-and-video) — Stable Diffusion 1.5 / 2.1 / SDXL / SDXL-Turbo, LCM-LoRA, SDXL-Lightning, Hyper-SD, LCM Dreamshaper, Stable Diffusion 3 / 3.5, FLUX.1, FLUX.2, FLUX 3 Image Klein, SD3 & FLUX ControlNet, IP-Adapter, Z-Image, SANA, Qwen-Image 2.1, LTX-Video, LTX-2, Wan, Wan 2.2 A14B (text and image to video), Wan 2.2 Animate, Wan 2.2 Fun (Control, InP, and Control-Camera at 5B and A14B), Wan 2.2 VACE-Fun, Wan 2.2 S2V (speech to video), Wan-Dancer (music to dance), SkyReels V2 diffusion forcing (long video, image to video, video extension), Self-Forcing (four-step causal text to video), Krea Realtime 14B (streaming text and video to video), SkyReels V3 reference to video, video extension, and talking avatar

## Documentation

| | |
| --- | --- |
| **[Inference guide](Docs/inference-guide.md)** | Choosing a backend, running a model locally, using Apple's Foundation Models. Start here. |
| **[Examples](Docs/examples.md)** | Complete examples across every modality, backend, and subsystem — compiled by CI in both Swift and Objective-C. |
| **[Installation](Docs/installation.md)** | Swift Package Manager, CocoaPods, and adding a companion package. |
| [Core ML language models](Docs/coreml-llm.md) | Converting a Hugging Face checkpoint and running it on device. |
| **[Companion packages](Docs/companions.md)** | InferKitMLX, InferKitFoundationModels, and InferKitAppleSwift: what each ships, and the full model gallery. |
| **[Model index](Docs/model-index.md)** | Every implemented model: its entry class, network class, the configuration preset or variant for the released weights, registered name, and base backend. |
| **[Model catalog](Docs/model-catalog.md)** | The descriptors an app lists, downloads, and configures models from, and the JSON manifest schema a plugin ships them in. |
| **[Plugins](Docs/plugins.md)** | Writing a plugin as an Objective-C bundle, a C library, or a program; signing it; and listing, trusting, and hosting plugins in an app. |
| **[C interface](Docs/c-api.md)** | Calling InferKit from C, C++, and Rust: a catalog model built by its identifier, runs with JSON and buffers, progress, cancellation, and who frees what. |
| **[Model parity](Docs/model-parity.md)** | Every implemented model, the reference it is measured against, and the number from the recorded run; the shared subsystems and which models depend on each. |
| **[Runtime hazards](Docs/mlx-runtime-hazards.md)** | Where MLX, Metal, and Core ML return a wrong answer quietly. Each entry carries an executable probe. |
| **[Porting candidates](Docs/porting-candidates.md)** | A survey of open-weight models from large vendors not yet supported, scored as future port candidates. Preliminary research. |
| **[Changelog](CHANGELOG.md)** | What each release contains. |
| **[Validation](Tools/validation-assets/manifest.json)** | Every model's reference-parity evidence, rebuildable with `Tools/validation-assets/fetch.py`. |

API reference is DocC:

```bash
Tools/docc/build.sh          # the core        (--preview to serve it, --all for the companions)
```

Do not use Xcode's Product ▸ Build Documentation for the core. Neither `xcodebuild docbuild` nor
the swift-docc-plugin extracts a symbol graph from a pure Objective-C SwiftPM target, so that path
produces an archive with no symbols in it and reports every ``NFKFoo`` link as
`'NFKFoo' doesn't exist`, with no symbol pages. `Tools/docc/build.sh` exists for exactly this
reason: it runs `clang -extract-api` over the public headers and hands the result to `docc`. The
Swift companions have no such problem and build either way.

## Build & test

```bash
Tools/build-all.sh --test                       # the core and all three companions
swift build && swift test                       # just the core
pod lib lint InferKit.podspec --quick           # the CocoaPods spec
```

Building a package produces object files and a module for SwiftPM to link, not a standalone binary.
For a binary to drop into a third-party app, build an XCFramework:

```bash
Tools/xcframework/build.sh                      # -> xcframework-build/InferKit.xcframework
```

That yields a universal static XCFramework with three slices — macOS (arm64 + x86_64), iOS device,
and iOS simulator — carrying the public headers.

The MLX companion packages too, through its own script:

```bash
Tools/xcframework/build-mlx.sh --verify
```

That emits `InferKitMLX.xcframework` (static) and `InferKitMLXDynamic.xcframework` (dynamic, with the
Metal library inside), arm64, three slices each. Each static slice carries the Metal library a consumer
of that slice ships.
`--verify` links a consumer against each and runs a model on the GPU, because a binary that links can
still fail to find its Metal library. `--variant`, `--slices`, and `--no-swift-interfaces` trim the
build and the output. A static consumer's binary grows by about 29 MB plus a 3.7 MB Metal library. A
dynamic consumer ships a 21 MB framework binary with the Metal library inside it.

[Docs/installation.md](Docs/installation.md) carries a linking recipe for each case — Xcode app,
framework, plug-in bundle, SwiftPM `binaryTarget`, your own static library — and the release-asset
matrix. The artifacts are not committed; they compress to about 64 MB across three release assets.

Prebuilt binaries for the latest release (v0.3.1):

- [`InferKit.xcframework.zip`](https://github.com/belisoful/InferKit/releases/download/v0.3.1/InferKit.xcframework.zip) (1.3 MB) — the core alone, no MLX
- [`InferKitMLX.xcframework.zip`](https://github.com/belisoful/InferKit/releases/download/v0.3.1/InferKitMLX.xcframework.zip) (38 MB) — static, core + MLX together, the best fit for most Objective-C apps
- [`InferKitMLXDynamic.xcframework.zip`](https://github.com/belisoful/InferKit/releases/download/v0.3.1/InferKitMLXDynamic.xcframework.zip) (25 MB) — one shared framework across several targets or plug-ins

The MLX companion's tests need the Metal library only Xcode's build system bundles, so run those
through `xcodebuild test -destination 'platform=macOS' -skipPackagePluginValidation` with each of its
three shared schemes in turn — `InferKitMLXTests`, `InferKitMLXExamples`, and `InferKitMLXObjCExamples`
(the library scheme `InferKitMLX` runs only the first of them). The parity suites read real checkpoints
from the validation store (`/Volumes/InferKit Models`), fetched by `Tools/validation-assets/fetch.py`, and skip where a
checkpoint is absent.
`InferKit.xcworkspace` opens all four packages in one window, each still built as its own package.
Its schemes cover every target; the core's suite splits across `InferKitTests` (620),
`InferKitExamples` (40), and `InferKitSwiftExamples` (34) — the same 694 `swift test` runs.

## Consumers

Built for [MetalForge](https://github.com/belisoful/MetalForge), an FCPX/Motion effects suite, but the
toolkit has no host dependency.

## License

MIT. See [LICENSE](LICENSE).
