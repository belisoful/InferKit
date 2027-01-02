# Model gallery

Every shipped MLX model, grouped by task, with its registered name and the value type it returns.

## Overview

Each model is a real MLX implementation (in `MLXNN`), not a stand-in, measured against its reference
implementation on the released weights and run through one of the base backends. Two access paths reach
the same model:

- **Direct factory** — `SomeModel.backend(…weightsURL:)` builds it from local weights (`nil` → random
  init). A download companion, `SomeModel.backend(…repo:weightsPath:revision:cacheDirectoryURL:)`,
  fetches the checkpoint from Hugging Face first. Variant models take an `@objc` enum
  (``NFKMLXRealESRGANVariant``, ``NFKMLXDepthVariant``, ``NFKMLXU2NetVariant``, ``NFKMLXYOLOVariant``,
  ``NFKMLXNAFNetVariant``, ``NFKMLXSwinIRVariant``, ``NFKMLXHATVariant``, ``NFKMLXSAMVariant``, ``NFKMLXWhisperVariant``).
  A model whose geometry lives in a release's `config.json` takes `backend(directoryURL:)` instead
  and reads the whole downloaded release.
- **By name** — ``NFKMLXReferenceModels/registerAll()`` registers every model, then
  ``NFKMLXModelRegistry/backend(named:weightsURL:)`` (local) or
  ``NFKMLXHub/backend(named:repo:weightsPath:revision:cacheDirectoryURL:)`` (download) builds by its
  registered name.

```swift
// By name, after registerAll():
NFKMLXReferenceModels.registerAll()
let depth = try NFKMLXModelRegistry.backend(named: "depth-anything-v2-small", weightsURL: url)
```

Every backend runs `runInference(for:)` synchronously and multi-second — call it off the render thread,
or submit a job for progress and cancellation. <doc:ModelIndex> lists, per model, the network class, the
configuration preset behind each registered name, and a construction line to copy.

### Image → image

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXRealESRGAN`` | `real-esrgan-x4` · `-anime` · `-x2` · `real-esrgan-general-x4v3` · `real-esrgan-anime-video-x4v3` | ×4 / ×2 super-resolution, RRDBNet and the later compact generator |
| ``NFKMLXSwinIR`` | `swinir-x4` | transformer super-resolution — every released checkpoint: classical ×2 / ×3 / ×4 / ×8, lightweight ×2 / ×3 / ×4, real-world ×4 medium and large |
| ``NFKMLXHAT`` | `hat-x4` · `hat-l-x4` · `real-hat-gan-x4` | hybrid attention super-resolution: window attention plus a channel-attention branch and overlapping cross-attention |
| ``NFKMLXNAFNet`` | `nafnet` | denoise / deblur (SIDD and GoPro at widths 32 and 64, REDS) |
| ``NFKMLXZeroDCE`` | `zero-dce` | low-light enhancement |
| ``NFKMLXZeroDCEPlus`` | `zero-dce-plus` | low-light enhancement with depthwise-separable convolutions and one shared curve |
| ``NFKMLXStyleTransfer`` | `fast-style-transfer` | one baked style per checkpoint |
| ``NFKMLXAdaIN`` | `adain` | arbitrary style transfer: any style image, no per-style checkpoint |
| ``NFKMLXColorizer`` | `colorizer-eccv16` | grayscale → color |
| ``NFKMLXSiggraphColorizer`` | `colorizer-siggraph17` | colorization (siggraph17): user color hints under ``NFKMLXSiggraphColorizer/hintKey``, applied where the mask under ``NFKMLXSiggraphColorizer/hintMaskKey`` is white |
| ``NFKMLXDDColor`` | `ddcolor` · `-paper` · `-artistic` | modern automatic colorization (learned color queries) |
| ``NFKMLXLaMa`` | `lama-inpaint` | mask-guided inpainting |
| ``NFKMLXStableDiffusionInpaint`` | `sd-inpaint` | latent-diffusion inpainting |
| ``NFKMLXCodeFormer`` | `codeformer` | face restoration; ``NFKMLXPhotoFaceBackend`` restores every face in a photograph |
| ``NFKMLXTAESD`` | `taesd` | tiny autoencoder: fast latent preview encode / decode |
| ``NFKMLXSDUNet`` / ``NFKMLXSDAutoencoder`` | — | the shared Stable Diffusion networks |

Each writes its result under `NFKOutputImage`.

### Image → 3D object

`NFKMLXTripoSR` reconstructs an object from one image and emits an `NFKMesh` under `NFKOutputMesh`:
positions, triangles, and a color per vertex, written as OBJ, PLY, or GLB. `NFKMLXStableFast3D` emits a
UV-textured `NFKMesh` with an `NFKMeshMaterial` (a base color texture, a tangent-space normal texture,
roughness, and metalness), written as GLB with the textures embedded. ``NFKMLXTrellisFactory`` generates an
object from one image or a prompt as a vertex-colored `NFKMesh` and an `NFKGaussianSplats` under
`NFKOutputGaussianSplats`, written as GLB and a splatting PLY. ``NFKMLXHi3DGenFactory`` estimates an
image's normal map with StableNormal-turbo and generates a vertex-colored `NFKMesh` from it with TRELLIS's
stages, returning the normal map under `NFKOutputImage` beside the mesh. ``NFKMLXTripoSGFactory`` generates an
object's surface from one image, or from a scribble and a prompt, as an `NFKMesh` through a rectified flow over
a set of latent tokens and an occupancy decoder. ``NFKMLXMIDI3DFactory`` generates a scene's objects from a
photograph and its segmentation, one `NFKMesh` per object under `NFKOutputMeshes` in one frame, through
TripoSG's transformer with attention across the objects.

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXTripoSR`` | `triposr` | single-image 3D reconstruction (vertex-colored mesh) |
| ``NFKMLXStableFast3D`` | `stable-fast-3d` | single-image 3D reconstruction (UV-textured mesh with a PBR material) |
| ``NFKMLXSPAR3D`` | `spar3d` | single-image 3D reconstruction through a sampled point cloud (UV-textured mesh with a PBR material, its points, and an environment map) |
| ``NFKMLXTrellisFactory`` | `trellis-image-large` | image-to-3D generation (vertex-colored mesh and 3D Gaussians) |
| ``NFKMLXTrellisFactory`` | `trellis-text-base`, `trellis-text-large`, `trellis-text-xlarge` | text-to-3D generation (vertex-colored mesh and 3D Gaussians) |
| ``NFKMLXHi3DGenFactory`` | `hi3dgen` | image-to-3D generation through a normal map (vertex-colored mesh) |
| ``NFKMLXTripoSGFactory`` | `triposg`, `triposg-scribble` | image-to-3D generation from one image, or from a scribble and a prompt (mesh) |
| ``NFKMLXMIDI3DFactory`` | `midi-3d` | image-to-scene generation from one image and its segmentation (a mesh per object) |

### Image → map

`NFKMLXDepthAnything`, `NFKMLXDepthAnything3`, and `NFKMLXMarigold` emit a grayscale depth map, and
`NFKMLXDepth3Estimator` reads Depth Anything 3's camera and ray map beside that depth; `NFKMLXStableNormal`
emits a normal map, each normal's components mapped from [−1, 1] to 8-bit RGB; the segmenters
(`NFKMLXSegFormer`, `NFKMLXDeepLab`, `NFKMLXBiSeNet`, `NFKMLXBiSeNetV2`) emit a grayscale class-label
map under `NFKOutputImage` — recover the class index as `round(gray · (classCount − 1))`.

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXDepthAnything`` | `depth-anything-v2-small` · `-base` · `-large` | monocular depth |
| ``NFKMLXDepthAnything3`` | `depth-anything-3-small` · `-base` · `-large` | monocular depth, rays, and camera (DA3) |
| ``NFKMLXMarigold`` | `marigold-depth` | diffusion depth |
| ``NFKMLXStableNormal`` | `stablenormal-turbo` | one-step diffusion surface normals |
| ``NFKMLXSegFormer`` | `segformer-b0` | transformer segmentation |
| ``NFKMLXDeepLab`` | `deeplabv3` | CNN segmentation |
| ``NFKMLXBiSeNet`` | `bisenet` | real-time segmentation (ResNet-18 context path) |
| ``NFKMLXBiSeNetV2`` | `bisenet-v2` | real-time segmentation (detail + semantic branches) |

### Matting, segmentation & faces

`NFKMLXU2Net`, `NFKMLXRVM`, `NFKMLXMODNet`, and `NFKMLXBiRefNet` produce a straight foreground plus an
alpha matte under `NFKOutputMask`; `NFKMLXSAM` segments from a point prompt; `NFKMLXRetinaFace` returns
`[NFKDetection]` with five-point landmarks through ``NFKMLXRetinaFaceDetector``.

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXU2Net`` | `u2net` · `u2netp` | salient-object matting |
| ``NFKMLXISNet`` | `isnet` | dichotomous segmentation, U²-Net's successor |
| ``NFKMLXRVM`` | `robust-video-matting` | recurrent video matting (MobileNetV3, or ResNet-50 as `robust-video-matting-resnet50`) |
| ``NFKMLXMODNet`` | `modnet` | trimap-free portrait matting |
| ``NFKMLXBiRefNet`` | `birefnet` | high-resolution background removal, MIT (Swin-v1-L + ASPPDeformable) |
| ``NFKMLXSAM`` | `sam` | promptable segmentation (ViT-B, ViT-L, ViT-H) |
| ``NFKMLXSAM3`` | `makeImageModel(fromHuggingFace:)` | SAM 3 and SAM 3.1: every instance a worded prompt names, segmented — the rotary ViT with its FPN neck, the CLIP text tower, and the DETR detector (text prompts only; box prompts and video are not ported) |
| ``NFKMLXSAM2`` | `backend(variant:release:weightsURL:)` | SAM 2 and SAM 2.1: Hiera encoder (tiny, small, base_plus, large), prompt encoder, mask decoder, and the video memory path, assembled by ``NFKMLXSAM2TrackerNet`` |
| ``NFKMLXRetinaFace`` | `retinaface-mobile025` | face detection with landmarks |
| ``NFKMLXFaceAlignment`` | — | five-point alignment to the CodeFormer template (RetinaFace or Vision) |

### Detection & pose

`NFKMLXYOLO`, `NFKMLXRTDetr`, and `NFKMLXRFDetr` return `[NFKDetection]` under `NFKOutputDetections`;
`NFKMLXPose` and `NFKMLXVitPose` return `[NFKKeypoint]` under `NFKOutputPose`.

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXYOLO`` | `yolo` | object detection (YOLOv8 n / s / m / l / x) |
| ``NFKMLXYOLOGenerations`` | `yolov9t` … `yolo26x` | YOLOv9, YOLOv10, YOLO11, YOLOv12 and YOLO26 — every released size; v10 and 26 need no suppression |
| ``NFKMLXRTDetr`` | `rtdetr` | object detection, Apache-2.0 (RT-DETR and RT-DETRv2, r18vd / r34vd / r50vd / r101vd; no NMS) |
| ``NFKMLXRFDetr`` | `rf-detr` | object detection, Apache-2.0 (RF-DETR nano / small / medium / base / large, Roboflow; no NMS) |
| ``NFKMLXRFDetrSegmentation`` | `rf-detr-seg` | instance segmentation, Apache-2.0 (RF-DETR segmentation nano / small / preview / medium / large / xlarge / xxlarge, Roboflow; boxes plus a mask per instance; no NMS) |
| ``NFKMLXTableTransformer`` | `backend(directoryURL:)` | table detection and table-structure recognition, MIT (Table Transformer, Microsoft; vanilla DETR + ResNet-18; no NMS; all five releases) |
| ``NFKMLXGroundingDINO`` | `grounding-dino-tiny`, `grounding-dino-base` | open-vocabulary detection, Apache-2.0 (Grounding DINO, IDEA Research; boxes each phrase of `NFKInputPrompt`) |
| ``NFKMLXGroundedSegmentation`` | `grounded-sam`, `grounded-sam-base` | grounded segmentation, Apache-2.0 (Grounding DINO + SAM ViT-B, MIDI-3D's label map; a palette mask and the detections) |
| ``NFKMLXPose`` | `pose-simplebaseline` | top-down pose |
| ``NFKMLXVitPose`` | `vitpose-base-simple` | top-down pose, Apache-2.0 (ViTPose base with the simple decoder, or the classic decoder as `vitpose-base`; DARK-refined keypoints) |

### Embeddings & reranking

The embedders return an L2-normalized vector under `NFKOutputEmbedding` — the key the core's
`NFKRemoteEmbeddingBackend` answers with too, so search code is engine-agnostic.
``NFKMLXModernBERTReranker`` scores a query against a list of documents and is an object rather than
a backend.

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXCLIP`` | `clip-vit-b-32` | image + text embeddings (CLIP ViT-B/32, B/16, L/14, L/14@336, and MetaCLIP weights) |
| ``NFKMLXSigLIP2`` | `siglip2-base-patch16-224` | image + text embeddings (SigLIP 2, multilingual; every fixed-resolution release from base to giant-opt) |
| ``NFKMLXQwen3Embedding`` | — | text embeddings (Qwen3-Embedding-0.6B, Matryoshka) |
| ``NFKMLXEmbeddingGemma`` | — | text embeddings (EmbeddingGemma-300M, bidirectional) |
| ``NFKMLXModernBERTReranker`` | — | cross-encoder reranking (gte-reranker-modernbert-base) |
| ``NFKMLXLaya`` | — | typed decisions (Laya, the open Jev: choice / score / noul about a state; root, typed-decisions, multilingual) |
| ``NFKMLXOpenJevDeBERTa`` | — | typed decisions (open-jev-deberta: one DeBERTa-v3-large pass over the state and every question) |
| ``NFKMLXOpenJev`` | — | typed decisions (Open-Jev 2B / 9B / 27B: a LoRA-adapted Qwen3.5 or Qwen3.8 scoring each candidate answer) |
| ``NFKMLXPplxDecider`` | `pplx-decider-flash-v1.2`, `pplx-decider-v1.2` | typed decisions (pplx-decider v1.2: a fine-tuned Qwen3.5 or Qwen3.8 reads the state and every question in one pass, a readout at each question's marker; the 27B packed to 4 bits) |
| ``NFKMLXChronos`` | — | time-series forecasting (Chronos-Bolt, quantile forecasts; an object) |
| ``NFKMLXTimesFM`` | ``NFKMLXTimesFMNet`` | time-series forecasting (TimesFM 2.5: decoder-only over patches, ten quantile channels and a continuous quantile head, autoregressive past 128 steps; the official forecasting flags; at parity with google-research/timesfm, forecasts within 1.6e-6 relative; LoRA fine-tune) |
| ``NFKMLXQwen3VLEmbedder`` | — | text + image embeddings in one space (Qwen3-VL-Embedding-2B, instruction-conditioned) |
| ``NFKMLXQwen3VLReranker`` | — | multimodal cross-encoder reranking (Qwen3-VL-Reranker-2B) |

### Language models

``NFKMLXLanguageBackend`` generates text from a downloaded release directory
(``NFKMLXLanguage/backend(directoryURL:)``) or a GGUF file (``NFKMLXLanguage/backend(ggufURL:)``):
`NFKInputPrompt` or `NFKInputMessages` in, `NFKOutputText` out, with the release's own chat template
rendered by ``NFKMLXChatTemplateRenderer``. It streams through the job, and takes a context window,
key-value cache quantization, chunked prefill, a prompt cache, a draft model for speculative decoding,
and JSON, JSON-Schema, or fixed-choice constrained decoding — each also settable from Objective-C through
``NFKMLXGenerationParameterKey``.

| Model | Factory | Architecture |
| --- | --- | --- |
| ``NFKMLXLanguage`` | `backend(directoryURL:)` | dense decoders (Qwen3, Qwen2, Llama) and the Qwen3-MoE / Mixtral mixtures |
| ``NFKMLXLanguage`` | `backend(ggufURL:)` | any dense `llama` / `qwen2` / `qwen3` GGUF (Q4_0 / Q5_0 / Q8_0 / Q4_K / Q6_K) |
| ``NFKMLXQwen4Exp`` | `qwen4-exp`; `backend(directoryURL:)` | Qwen3.8-Flash-Next: hyper-connections, hashed n-gram per-layer embeddings, a sparse-attention indexer, 512 experts |
| ``NFKMLXHybridLanguage`` | `qwen3.5`; `backend(directoryURL:)` | Qwen3.5 / 3.6 / 3.8: gated delta-rule recurrence with full attention every fourth layer |
| ``NFKMLXMamba`` | `codestral-mamba`; `backend(directoryURL:)` | Codestral-Mamba: a Mamba-2 selective-scan state-space decoder, the first SSM (released 7B at bf16 logit cosine 0.9999146, greedy 12/12) |
| ``NFKMLXGraniteHybrid`` | `granite-4.0-h`, `granite-4.0-h-tiny`; `backend(directoryURL:)`, `backend(directoryURL:residency:)` | Granite 4.0-H: a hybrid Mamba/attention decoder reusing the Mamba-2 mixer, dense and MoE, with on-device LoRA fine-tuning (released h-1b at float32 logit cosine 1.0, greedy 12/12) |
| ``NFKMLXNemotronH`` | `nemotron-nano-2`, `nemotron-3-nano-4b`; `backend(directoryURL:)` | Nemotron Nano 2 and Nemotron 3 Nano: a hybrid Mamba/MLP/attention decoder reusing the Mamba-2 mixer, with on-device LoRA fine-tuning and the 4B drafting for the 9B (tiny logit cosine 1.0; Nemotron-Nano-9B-v2 streamed at float32 logits 0.99999999997890; Nemotron 3 Nano 4B float32 logits 0.99999999999437) |
| ``NFKMLXGemma3`` | `backend(directoryURL:)` | Gemma 3 (270M to 27B: instruction-tuned, pretrained, quantization-aware; FunctionGemma 270M), tools, constrained output: sliding/full attention, a hybrid key-value cache, the release's chat template, through ``NFKMLXGemma3Backend`` |
| ``NFKMLXGemma3n`` | `backend(directoryURL:)` | Gemma 3n (E2B, E4B): AltUp's four residual copies, LAuReL, per-layer embeddings, activation sparsity, key-value sharing, through ``NFKMLXGemma3nBackend`` |
| ``NFKMLXGemmaLanguage`` | `backend(directoryURL:)` | Gemma 4 (E-series, 26B-A4B mixture, 12B unified) through ``NFKMLXGemmaBackend``; a Gemma 3 release is routed to ``NFKMLXGemma3``, a Gemma 2 one to ``NFKMLXGemma2`` |
| ``NFKMLXDeepSeek`` | ``NFKMLXDeepSeekBackend`` | DeepSeek V4 and V4.1: multi-head latent attention over a mixture of experts, with V4.1's shared compressed cache, n-gram memory, image tower and ``NFKMLXDeepSeekDraftStack``. Generation is incremental through ``NFKMLXDeepSeekCache`` (the arithmetic is measured; the released weights exceed a workstation) |
| ``NFKMLXGemma2`` | `gemma-2-2b-it`; `backend(directoryURL:)` | Gemma 2 on the Gemma 3 decoder at its own geometry, through ``NFKMLXGemma3Backend``, with on-device LoRA fine-tuning |
| ``NFKMLXGemma2Net`` | — | Gemma 2, the SANA text encoder |
| ``NFKMLXT5Encoder`` | `encoder(configuration:directory:)` | T5 v1.1 and umT5 encoders, the LTX and Wan text conditioning |

``NFKMLXModelSizing`` answers whether a release fits the machine before any weight loads.

### Translation

Every translator reads `NFKInputPrompt` with `NFKParameterTargetLanguage` (BCP-47, required) and
`NFKParameterSourceLanguage` (optional) and returns `NFKOutputText`; the decode is tuned through
``NFKMLXTranslationParameterKey``.

| Class | Registered name | What it does |
| --- | --- | --- |
| ``NFKMLXMarian`` | `opus-mt` | OPUS-MT, one Helsinki-NLP release per language pair (or target group); built from a directory, a repo, or two language tags |
| ``NFKMLXM2M100`` | `m2m100`, `small100` | M2M-100 418M / 1.2B and SMaLL-100, 100 languages many-to-many; the source detected when omitted |
| ``NFKMLXNLLB`` | `nllb-200` | NLLB-200 distilled 600M / 1.3B / distilled 1.3B / 3.3B, 202 languages on the M2M-100 network |
| ``NFKMLXMADLAD`` | `madlad400-3b-mt` | MADLAD-400 3B-MT, 400+ languages over T5, float32 or bfloat16 |
| ``NFKMLXTranslateGemma`` | `translategemma` | TranslateGemma 4B / 12B / 27B, Gemma 3 driven by its translation template; greedy |
| ``NFKMLXSeedX`` | `seed-x` | Seed-X PPO 7B / Instruct 7B, a Mistral 7B prompted for 28 languages; greedy |
| ``NFKMLXHYMT`` | `hy-mt1.5`, `hy-mt2`, `hy-mt2-30b-a3b`, `hunyuan-mt`, `hunyuan-mt-chimera` | HY-MT1.5 / Hy-MT2 1.8B and 7B, Hy-MT2 30B-A3B (a mixture of experts that pages), and Hunyuan-MT 7B, Hunyuan decoders prompted for 38 languages; Hunyuan-MT-Chimera 7B fuses candidate translations; greedy |

### Vision-language

| Model | Factory | Task |
| --- | --- | --- |
| ``NFKMLXSmolVLM`` | `load(directoryURL:)` | an image and a question → an answer (SmolVLM2 256M, 500M, 2.2B) |
| ``NFKMLXGemma3`` | `load(directoryURL:)` | an image and a question → an answer (Gemma 3 4B: SigLIP so400m at 896, 256 soft tokens, bidirectional attention among them) |
| ``NFKMLXShieldGemma2`` | `backendWithDirectoryURL:error:` | an image → a verdict per safety policy (ShieldGemma 2 4B: the release's policies or a consumer's own) |
| ``NFKMLXT5Gemma2`` | `backend(directoryURL:)` | a prompt and images → text (T5Gemma 2 270M-270M, 1B-1B, 4B-4B: a Gemma 3 encoder-decoder) |
| ``NFKMLXGemma3n`` | `load(directoryURL:)` | an image or a clip and a question → an answer (MobileNetV5-300M at 768 → 256 soft tokens; a USM Conformer → 188) |
| ``NFKMLXQwen3VL`` | — | the Qwen3-VL-2B vision tower (2-D rotary ViT, deepstack) |
| ``NFKMLXPixtral`` | — | Pixtral 12B (2-D rotary ViT + GELU connector + Mistral-Nemo decoder) |
| ``NFKMLXFlorence2`` | `backend(directoryURL:)` | Florence-2 (base, large, and their fine-tuned -ft releases): an image + a task token → text, plus boxes for the localization tasks (DaViT + BART) |
| ``NFKMLXTrOCR`` | `backend(directoryURL:)` | TrOCR: a handwriting-line image → its transcription (ViT encoder + trocr decoder) |
| ``NFKMLXSa2VA`` | `backend(directoryURL:)` | Sa2VA, every release (InternVL, Qwen3-VL, Qwen2.5-VL, and LLaVA-1.5 families; SAM 2 or SAM 3 grounding): an image + a referring prompt → text, plus a mask when the answer carries `[SEG]` |
| ``NFKMLXPhi4MM`` | `phi-4-multimodal`; `backend(directoryURL:precision:)` | Phi-4-multimodal: a prompt or conversation with any number of pictures and clips → text (SigLIP + Conformer + Phi-4-mini with a mixture of LoRAs); text logits 0.9999999999965636; speech encoder 0.9999999999982836, logits 0.9999999999994174; vision SigLIP 0.9999999999468102, logits 0.9999999999986776; vision with speech 0.9999999999993611; every answer exact |
| ``NFKMLXBagel`` | `bagel-7b-mot`; `backend(directoryURL:)` | BAGEL-7B-MoT: an image and a question → an answer; a prompt → an image; an image and an instruction → the edited image (SigLIP + Qwen2.5-7B mixture of transformers + FLUX.1 autoencoder) |
| ``NFKMLXGemma4ConditionalGeneration`` | — | the tri-modal Gemma 4 chain: image and audio towers fused into the decoder |

### Video

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXRIFE`` | `rife` | frame interpolation (HDv3, midpoint) |
| ``NFKMLXRIFEv4`` | `rife-v4` · `rife-v4-clip` | frame interpolation (v4): any point between the frames under ``NFKMLXRIFEv4/timestepKey``, the midpoint by default; the clip backend doubles a clip's frame rate |
| ``NFKMLXRAFT`` | `raft` | optical flow |
| ``NFKMLXVideoSR`` | `video-super-resolution` | recurrent video super-resolution (BasicVSR ×4) |
| ``NFKMLXVJEPA2`` | `backend(directoryURL:)` | self-supervised video features, and ranked classes from the Something-Something v2 and Diving48 releases, MIT (V-JEPA 2, Meta; 3D-RoPE ViT-L, ViT-H, or ViT-g) |
| ``NFKMLXCosmosTokenizer`` | `cosmos-tokenizer-ci8x8` … `cosmos-tokenizer-dv8x16x16` | image and causal video tokenizers: a continuous latent or discrete FSQ tokens, and the reconstruction (Cosmos Tokenizer, NVIDIA; ten releases) |
| ``NFKMLXSDUpscaler`` | `sd-x4-upscaler` | diffusion ×4 upscaler |
| ``NFKMLXVideoBackend`` | — | the clip backend: an `NFKVideoAsset` in, every frame through a sequence transform, a new clip out |

The recurrent models (`NFKMLXRVM`, `NFKMLXVideoSR`) thread a hidden state across frames through their
`*Net.forward` / `upscaleSequence` entry points; `NFKMLXRIFE.clipBackend` and
`NFKMLXVideoSR.clipBackend` run a whole clip through ``NFKMLXVideoBackend``.

### Audio

The separators read `NFKInputAudio` and return one or more `NFKAudioAsset`s; the codecs return the
reconstruction under `NFKOutputAudio` and expose their tokens through `encode` / `decode`;
`NFKMLXWhisper` returns text (and `[NFKAudioSegment]` under `NFKOutputSegments` when timestamps are
on); the voice-activity detectors return `[NFKAudioSegment]`; `NFKMLXAudioTagger` returns
`[NFKClassification]` under `NFKOutputClassifications`.

| Model | Name | Task |
| --- | --- | --- |
| ``NFKMLXDemucs`` | `demucs` | 4-stem music separation (Demucs v2) |
| ``NFKMLXHTDemucs`` | `htdemucs` | 4- or 6-stem music separation (Hybrid Transformer Demucs v4; `htdemucs-6s`, and the fine-tuned bag) |
| ``NFKMLXConvTasNet`` | `conv-tasnet` | speech separation |
| ``NFKMLXDenoiser`` | `denoiser` | speech noise suppression |
| ``NFKMLXMPSENet`` | `mpsenet` | speech enhancement (MP-SENet, magnitude + phase) |
| ``NFKMLXGTCRN`` | `gtcrn` | real-time speech enhancement (GTCRN, ~48K params) |
| ``NFKMLXSGMSE`` | `sgmse` | score-based generative dereverberation / enhancement (SGMSE+, NCSN++) |
| ``NFKMLXStoRM`` | `storm` | few-step stochastic regeneration (StoRM: predictor + conditioned score) |
| ``NFKMLXMossFormer2SENet`` | `mossformer2-se` | full-band 48 kHz speech enhancement (MossFormer2 SE) |
| ``NFKMLXMossFormer2SRNet`` | `mossformer2-sr` | 48 kHz speech super-resolution (MossFormer2 SR: mel-to-mel backbone + Snake HiFi-GAN + bandwidth substitution) |
| ``NFKMLXDeepFilterNet`` | `deepfilternet3` | real-time 48 kHz speech denoising (DeepFilterNet3, ~2.3M params) |
| ``NFKMLXVoiceRestore`` | `voicerestore` | flow-matching universal speech restoration (VoiceRestore + BigVGAN, ~301M) |
| ``NFKMLXResembleEnhance`` | `resemble-enhance` | five-network general speech restoration (STFT-mask denoiser + IRMAE/CFM latent flow matching + UnivNet LVC vocoder) |
| ``NFKMLXMetricGANPlus`` | `metricgan-plus` | speech enhancement (MetricGAN+, a two-layer BLSTM magnitude mask) |
| ``NFKMLXCMGAN`` | `cmgan` | speech enhancement (CMGAN, a conformer metric GAN with mask + complex decoders) |
| ``NFKMLXFRCRN`` | `frcrn` | speech enhancement (FRCRN, two complex UNets with frequency-recurrent FSMNs) |
| ``NFKMLXNUWave2`` | `nuwave2` | diffusion bandwidth extension to 48 kHz (NU-Wave 2, short-time Fourier convolutions, 8-step DDIM) |
| ``NFKMLXApollo`` | `apollo` | music codec-artifact restoration at 44.1 kHz (Apollo, 80-band Roformer; CC-by-SA weights) |
| ``NFKMLXDAC`` | `dac` | neural audio codec (Descript, 44.1 / 24 / 16 kHz) |
| ``NFKMLXSNAC`` | `snac` | multi-scale neural audio codec (24 kHz speech; 32 / 44.1 kHz music) |
| ``NFKMLXBigVGAN`` | `bigvgan-v2-24khz` | anti-aliased SnakeBeta vocoder (BigVGAN v2, mel → waveform copy-synthesis) |
| ``NFKMLXMimi`` | `mimi` | transformer-in-codec neural audio codec (Kyutai Mimi, 24 kHz → 12.5 Hz, split RVQ) |
| ``NFKMLXBasicPitch`` | `basic-pitch` | music transcription: audio to notes, as an `NFKMIDISequence` |
| ``NFKMLXAllInOne`` | `allin1` | music structure: beats, downbeats, tempo, and labeled sections |
| ``NFKMLXMuScriptor`` | `muscriptor` | multi-instrument transcription: audio to one MIDI track per instrument |
| ``NFKMLXHFTTransformer`` | `hft-transformer` | piano transcription: onset, offset, multi-pitch, and velocity |
| ``NFKMLXWhisper`` | `whisper-tiny` | speech → text (tiny / base / small / medium / large / large-v3 / large-v3-turbo, timestamps) |
| ``NFKMLXNemotronASR`` | `nemotron-asr-streaming`; `backend(directoryURL:)` | speech → text, live (Nemotron ASR Streaming 0.6B, cache-aware FastConformer + RNN-T; 80–1120 ms chunks) |
| ``NFKMLXParakeet`` | `parakeet-tdt`; `backend(directoryURL:)` | speech → text (Parakeet-TDT 0.6B v2, FastConformer + token-and-duration transducer; per-token timestamps) |
| ``NFKMLXGraniteSpeech`` | `granite-speech-3.3-2b`; `backend(directoryURL:)` | speech → text (Granite Speech 3.3-2b: Conformer encoder + BLIP-2 Q-former + dense Granite decoder, audio LoRA folded; transcribes the validation clip exactly) |
| ``NFKMLXVoxtral`` | `voxtral-mini-3b`; `backend(directoryURL:)` | speech → text (Voxtral-Mini 3B: Whisper encoder + 2-linear projector + Llama decoder, tekken tokenizer; transcribes the validation clip exactly) |
| ``NFKMLXCanary`` | `canary-1b-v2`; `backend(directoryURL:)` | speech → text (Canary-1B-v2: biased FastConformer encoder + Transformer attention encoder-decoder; multitask ASR/translation; transcribes the validation clip exactly) |
| ``NFKMLXWav2Vec2`` | `backend(directoryURL:)` | speech → text and features (Wav2Vec2 and HuBERT, every size: convolutional feature encoder + transformer; CTC releases transcribe exactly; CTC fine-tune) |
| ``NFKMLXWav2Vec2Bert`` | `backend(directoryURL:)` | speech → features (W2V-BERT 2.0: Kaldi filterbanks + relative-key Conformer, output 0.99999999999633; CTC fine-tune with the output adapter) |
| ``NFKMLXVAD`` | `vad-marblenet` | voice-activity detection (MarbleNet) |
| ``NFKMLXSileroVAD`` | `silero-vad` | voice-activity detection (Silero v6, streaming) |
| ``NFKMLXAudioTagger`` | `audio-tagger-panns` | audio tagging |

### Text → speech & music

| Model | Factory | Task |
| --- | --- | --- |
| ``NFKMLXVoice`` | `makeSpeechBackend(phonemize:)` | FastSpeech2 conformer + the paired HiFi-GAN (LJSpeech) |
| ``NFKMLXKokoro`` | `backend(directoryURL:voiceName:)` | Kokoro-82M (StyleTTS2 / iSTFTNet), a phoneme string in |
| ``NFKMLXChatterbox`` | `chatterbox` | text → speech in a cloned voice (VoiceEncoder + S3 tokenizer + T3 Llama + S3Gen flow matching + HiFT, 24 kHz) |
| ``NFKMLXQwen3TTS`` | `qwen3-tts-12hz-0.6b-base`, `-0.6b-customvoice`, `-1.7b-base`, `-1.7b-customvoice`, `-1.7b-voicedesign` | text → speech in a cloned, named, or described voice (Qwen3 talker + code predictor + 12 Hz speech tokenizer, 24 kHz) |
| ``NFKMLXTTS`` | — | a phonemizer, an acoustic model, and a vocoder chained by hand |
| ``NFKMLXMusicBackend`` | `NFKMLXMusic3.backend(directoryURL:)` | MiniMax Music 3: description + lyrics → stereo 44.1 kHz music (`minimax-music3`; separately licensed weights, ~27 GB or 7.7 GiB quantized) |
| ``NFKMLXStableAudioGenerator`` | `NFKMLXStableAudioGenerator.backend(directoryURL:)` | Stable Audio Open 1.0: description → up to 47.55 s of stereo 44.1 kHz sound or music (`stable-audio-open-1.0`; Stability AI Community License, ~5.3 GB) |

Every voice writes a WAV `NFKAudioAsset` under `NFKOutputAudio`, the container the core's
`NFKRemoteSpeechBackend` writes too.

### Text → image & video

The diffusion pipelines are covered in <doc:DiffusionAndSchedulers>.

| Pipeline | Networks | Task |
| --- | --- | --- |
| ``NFKMLXBackend`` / ``NFKMLXTextToImage`` | SD UNet + VAE + CLIP towers; ``NFKMLXSDLoRA`` for a released adapter | Stable Diffusion 1.5, 2.1, SDXL, SDXL-Turbo; LCM-LoRA, SDXL-Lightning, Hyper-SD, LCM Dreamshaper |
| ``NFKMLXZImageGenerator`` / ``NFKMLXZImagePipeline`` | ``NFKMLXZImageTransformerNet`` + the Flux VAE + Qwen3 | Z-Image text-to-image from a release, staged where it does not fit whole, with the transformer's main layers streamed where its stage does not; image-to-image through the pipeline |
| ``NFKMLXSANAPipeline`` | ``NFKMLXSANATransformerNet`` + ``NFKMLXDCAutoencoderNet`` + Gemma 2 | SANA text-to-image |
| ``NFKMLXLTXVideoGenerator`` / ``NFKMLXLTXPipeline`` | ``NFKMLXLTXTransformer`` + ``NFKMLXLTXVideoVAE`` + T5-XXL | LTX-Video text-to-video |
| ``NFKMLXLTX2Generator`` / ``NFKMLXLTX2Pipeline`` | ``NFKMLXLTX2TransformerNet`` + both LTX-2 decoders + the vocoder + the text connectors + Gemma | LTX-2.3, LTX-2.3's distilled 1.1 refresh (Lightricks' single-file transformer with its single-file upscalers), LTX-2.5, and LTX-2.5's full transformer: a clip and its soundtrack from one prompt, its length from the duration head and its prompt from the enhancer where asked, staged and streamed where a stage does not fit; LTX-2.5 adds the diffusion decoder (``NFKMLXLTX2DiffusionDecoderNet``, with its keyframe-aware decode), the two-stage distilled recipe through the spatial latent upsampler, and the temporal latent upsampler (``NFKMLXLTX2LatentUpsamplerNet``), and its Diffusion Fidelity Rendering recipe (``NFKMLXLTX2DFR``); LoRA and QLoRA fine-tuning |
| ``NFKMLXWanVideoGenerator`` / ``NFKMLXWanPipeline`` | ``NFKMLXWanTransformerNet`` + ``NFKMLXWanVideoVAENet`` + umT5 | Wan text-to-video, and Wan 2.2 T2V-A14B and I2V-A14B over two experts (image-to-video from a first and an optional last frame) |
| ``NFKMLXWanAnimateGenerator`` | ``NFKMLXWanAnimateNet``, ``NFKMLXWanAnimateImageEncoderNet``, ``NFKMLXWanVideoVAENet`` | Wan 2.2 Animate 2: a reference character driven by a video's motion, end to end from a release directory (standard and distilled; streamed or packed to fit the transformer) |
| ``NFKMLXWanFunGenerator`` | ``NFKMLXWanFunPipeline``, ``NFKMLXWanTransformerNet``, ``NFKMLXWanVideoVAENet`` | Wan 2.2 Fun: a control video, a start and an end image, a masked video, or a camera trajectory, at 5B and A14B, end to end from the original-layout release directories (final latents against VideoX-Fun 0.9999999999998469 for 5B Control, 0.9999999999998088 for A14B Control; LoRA against DiffSynth-Studio and VideoX-Fun) |
| ``NFKMLXWanFunGenerator`` (VACE-Fun) | ``NFKMLXWanFunPipeline``, ``NFKMLXWanTransformerNet``, ``NFKMLXWanVideoVAENet`` | Wan 2.2 VACE-Fun A14B: a control video, or a video kept outside a mask, with subject reference images, end to end from the original-layout release directory (final latents against VideoX-Fun 0.9999999999998047; LoRA of the VACE blocks against DiffSynth-Studio) |
| ``NFKMLXWanS2VGenerator`` | ``NFKMLXWanS2VNet``, ``NFKMLXWanVideoVAENet``, ``NFKMLXWav2Vec2Net`` | Wan 2.2 S2V 14B: a reference image speaking or singing a speech track, optionally driven by a pose video, end to end from the original-layout release directory (the clip against Wan-Video/Wan2.2's own `WanS2V.generate` 0.9999999999707869; LoRA against DiffSynth-Studio) |
| ``NFKMLXWanDancerGenerator`` | ``NFKMLXWanDancerNet``, ``NFKMLXWanVideoVAENet``, ``NFKMLXWanAnimateImageEncoderNet``, ``NFKMLXWanDancerMusic`` | Wan-Dancer 14B: a reference image dancing to a music track, keyframes planned over the whole track and rendered at 30 fps, end to end from the release directory (the clip against Wan-Video/Wan-Dancer's own pipeline 0.9999999999652606 or closer; LoRA against DiffSynth-Studio) |
| ``NFKMLXSkyReelsV2Generator`` | ``NFKMLXWanTransformerNet``, ``NFKMLXWanVideoVAENet`` | SkyReels V2 diffusion forcing (1.3B 540P, 14B 540P, 14B 720P): a clip of any length from a prompt, a first frame, or a video it continues, each latent frame on its own schedule, end to end from the diffusers release directory (the clip against diffusers' diffusion-forcing pipelines 0.9999999999989612 or closer; LoRA against finetrainers) |
| ``NFKMLXSelfForcingGenerator`` | ``NFKMLXWanTransformerNet``, ``NFKMLXWanKeyValueCache``, ``NFKMLXWanVideoVAENet`` | Self-Forcing DMD: Wan 2.1 T2V 1.3B causal and distilled to four steps, three latent frames a block through a key-value cache, end to end from the release directory (the clip against guandeh17/Self-Forcing's causal pipeline 0.9999999999950675 or closer; the DMD distillation against the official trainer) |
| ``NFKMLXKreaRealtimeGenerator`` | ``NFKMLXWanTransformerNet``, ``NFKMLXWanKeyValueCache``, ``NFKMLXWanVideoVAENet`` | Krea Realtime 14B: Wan 2.1 T2V 14B causal and distilled to four steps, three latent frames a block from a prompt or a source video, the cache rebuilt from the latest frames before each block and each block decoded as it is denoised, so a stream (``NFKMLXKreaRealtimeSession``) has no length bound (the clip against the release's own modular blocks 0.9999999999985849 or closer; LoRA against DiffSynth-Studio) |
| ``NFKMLXSkyReelsV3ReferenceGenerator`` | ``NFKMLXWanTransformerNet``, ``NFKMLXWanVideoVAENet`` | SkyReels V3 R2V 14B: the subjects of up to four reference images filmed in eight steps, each image a latent frame after the clip's own, end to end from the diffusers release directory (against SkyReels-V3's own pipeline; LoRA against finetrainers) |
| ``NFKMLXSkyReelsV3ExtensionGenerator`` | ``NFKMLXWanTransformerNet``, ``NFKMLXWanVideoVAENet`` | SkyReels V3 V2V 14B: a video continued in its shot for 5 to 30 seconds or across a cut for 2 to 5, each by its own transformer in eight steps, end to end from the original-layout release directory (against SkyReels-V3's own pipelines; LoRA against DiffSynth-Studio) |
| ``NFKMLXSkyReelsV3AvatarGenerator`` | ``NFKMLXSkyReelsV3AvatarNet``, ``NFKMLXWanVideoVAENet`` | SkyReels V3 A2V 19B: a portrait speaking a track for as long as the track, four steps a clip with an audio cross-attention in every block, end to end from the original-layout release directory (against SkyReels-V3's own pipeline and audio preprocessing; LoRA against DiffSynth-Studio) |
| ``NFKMLXQwenImageGenerator`` / ``NFKMLXQwenImagePipeline`` | ``NFKMLXQwenImageNet`` + the Wan VAE at `.qwenImage21` + a Qwen3-VL 8B text encoder | Qwen-Image 2.1 text-to-image (Qwen Research License, non-commercial) |
| ``NFKMLXSD3Generator`` / ``NFKMLXSD3Pipeline`` | ``NFKMLXSD3TransformerNet`` + ``NFKMLXSDAutoencoder`` + CLIP/T5 | Stable Diffusion 3 / 3.5 text-to-image from a release, staged where it does not fit whole; the released SD3.5-medium transformer and VAE at parity with diffusers (velocity 0.99999999999971) |
| ``NFKMLXFlux`` / ``NFKMLXFluxPipeline`` | ``NFKMLXFluxTransformerNet`` + ``NFKMLXSDAutoencoder`` (`.flux`) + CLIP-L/T5 | FLUX.1 text-to-image |
| ``NFKMLXSD3ControlNetPipeline`` | ``NFKMLXSD3ControlNetNet`` + ``NFKMLXSD3TransformerNet`` + ``NFKMLXSDAutoencoder`` | SD3 ControlNet: a spatial control image steers generation |
| ``NFKMLXFlux2`` | ``NFKMLXFlux2TransformerNet`` + ``NFKMLXSDAutoencoder`` (`.flux2`) + ``NFKMLXFlux2LatentCodec`` + a Qwen3 | FLUX.2 [klein] text-to-image, end to end |
| ``NFKMLXFlux3`` | ``NFKMLXFlux3TransformerNet`` + ``NFKMLXSDAutoencoder`` (`.flux2`) + ``NFKMLXFlux2LatentCodec`` + a Qwen3-VL 4B | FLUX 3 Image Klein text-to-image, editing and layout, end to end |
| ``NFKMLXFluxControlNetPipeline`` | ``NFKMLXFluxControlNetNet`` + ``NFKMLXFluxTransformerNet`` + ``NFKMLXSDAutoencoder`` (`.flux`) | FLUX.1 ControlNet: a spatial control image steers generation |

## Topics

### Related

- <doc:ModelIndex>
- <doc:BringYourOwnBackends>
- <doc:DiffusionAndSchedulers>
- <doc:WeightsAndConversion>
