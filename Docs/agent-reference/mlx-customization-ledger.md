<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX customization ledger

Every shipped MLX model, with the customization outcome the parity rule requires. The rule and the
minimum shipped set are in [mlx-training.md](mlx-training.md) ("Customization is part of parity").
This file is the index: one row per model entry, so a session can see what is settled, claim a model,
and know what it has to read before it writes the recipe. The prose that explains a ruling belongs in
the model's own `mlx-models-<class>.md` entry, not here.

**Triaged 2026-09-24** over the 164 model entries in the seventeen class files; three entries added
2026-09-25 (Wav2Vec2 / HuBERT, W2V-BERT 2.0, TimesFM 2.5) shipped with their recipes. The fifteen rows left
`uncertain` were settled on 2026-09-25 from each reference's own training code (below).

## How to use it

- Picking up a model → read its row, then its entry, then the reference file the row names.
- Shipping a recipe → follow the minimum shipped set in `mlx-training.md`, then update this row AND
  the model's entry AND the listings in [mlx-parity-checklist.md](mlx-parity-checklist.md).
- A row marked `uncertain` is not a gap in the model. It is a gap in what has been read. The row
  names the file that settles it. Resolve it to `trainable`, `offline`, or `untrainable` before
  writing any code, because the answer decides whether there is code to write.

## Legend

| Outcome | Meaning |
| --- | --- |
| `ships` | The customization path is shipped end to end and reachable without `@testable`. |
| `trainable` | A path can be implemented on an Apple-silicon device. The level names which one. |
| `offline` | The reference recipe needs what a device cannot hold. The row names what. |
| `untrainable` | No differentiable objective, or the reference publishes no training code. |
| `uncertain` | Neither the entry nor the source settles it. The row names what would. |

Levels are `probe`, `head-retarget`, `zero-reference`, `LoRA`, and `full`, as `mlx-training.md`
defines them.

**A public builder is not evidence of a training path.** Qwen4-Exp and Mamba-2 have fully public
builders and are offline on size. Feasibility and reachability are separate questions,
and a row answers the first. The `Reach` column answers the second.

## Support levels

[removal-candidates.md](../removal-candidates.md) ("Applied levels") defines the levels. A model at level 2
or 3 keeps its outcome and its recipe. Its tiny-geometry training tests and its train → save → reload
round trip keep running. A training test that loads a retired release's weights skips, and
`IK_TEST_RETIRED=1` runs it.

| Model | Level | Released-weight tests retired | Released weights still tested |
| --- | --- | --- | --- |
| Colorizer ECCV-16 | 3 | `colorizer-eccv16` | none |
| Zero-DCE | 3 | `zero-dce` | none |
| LTX-Video 0.9.0 | 3 | `ltx-video-0.9.0` | none; its LoRA recipe keeps its tiny-geometry tests and round trip |
| SAM, the original | 3 | `sam-vit-b`, `sam-vit-l`, `sam-vit-h` | none |
| Hunyuan-MT 7B | 3 | `hunyuan-mt-7b` | none; Chimera 7B stays at level 0 |
| Whisper large-v2 | 3 | `whisper-large-v2` | none; the other Whisper sizes stay at level 0 |
| RT-DETR v1 | 3 | `rtdetr`, `rtdetr-r18vd`, `rtdetr-r34vd`, `rtdetr-r101vd` | none; RT-DETRv2 tests all four geometries |
| U²-Net | 3 | `u2net`, `u2netp` | none; IS-Net and BiRefNet stay at level 0 |
| RIFE HDv3 | 3 | `rife` | none; RIFE v4 tests the frame and clip backends |
| Table Transformer structure v1 | 3 | `table-transformer-structure-recognition` | none; v1.1-all carries its seam, backend, and loss tests |
| DeepSeek V4 Flash, V4 Pro | 3 | none existed | none |
| Qwen2 dense | 3 | none existed | none |
| SD3 Medium | 3 | none existed | none |
| YOLOv8 | 2 | `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x` | nano |
| Depth Anything V2 | 2 | `depth-anything-v2-base`, `depth-anything-v2-large` | small |
| Gemma 2 | 2 | `gemma-2-9b`, `gemma-2-27b` | 2B |
| M2M-100 | 2 | `m2m100-1.2b` | 418M |
| Gemma 3n | 2 | `gemma3n-e4b` | E2B |
| Stable Diffusion 2.1 base, BiSeNet V1, SimpleBaseline pose, Colorizer SIGGRAPH-17, fast style transfer, Demucs v2, Parakeet-TDT v2, Qwen2-MoE, Mixtral, FastSpeech2 with HiFi-GAN, TripoSR, LTX-2.3, Chronos-Bolt | 2 | none; each already tests one size at one precision | the one size |

## Summary

| Outcome | Rows |
| --- | --- |
| `ships` | 126 |
| `trainable`, no recipe yet | 0 |
| `offline` | 41 |
| `uncertain` | 0 |
| `untrainable` | 22 |
| Shared infrastructure, no objective of its own | 2 |
| Total rows | 191 |

A row that rules on two parts or sizes of one model, such as `trainable (T3) / offline (HiFT)` or
`ships at 2B and 4B, offline at 27B`, counts under its first outcome.

The model entries become 191 rows because a few entries take one ruling for several symbols: the
generation pipelines share a row, the schedulers share a row, and Gemma's parameter-free adapters
share a row.

One hundred twenty-six rows ship a recipe and 0 models are trainable with none written. That is the size of
the work the rule creates.

The largest single finding: **the detector losses are published and portable.** ultralytics ships
`v8DetectionLoss` over `TaskAlignedAssigner`, and transformers maps the RT-DETR and RF-DETR families
onto Hungarian matchers this package already reproduces in `NFKMLXHungarian`. Three of those were
read on disk rather than assumed. Detection was previously set aside as too expensive to port, and
that call was wrong.

The second: **the speech restoration and source separation models whose objective has no adversary ship at
`full`:** GTCRN, NU-Wave 2, Conv-TasNet, the Denoiser, FRCRN, MossFormer2 SE, SGMSE+, StoRM, DeepFilterNet3,
Demucs, and HT Demucs.

## Depth, segmentation, matting

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXSAM2` | ships | head-retarget | public | The reference's `MultiStepMultiMasksAndIous`, trunk and memory path frozen. |
| `NFKMLXSAM3` | ships | head-retarget | public | `odinw_text_only_train.yaml`'s matcher and losses. A full fine-tune is offline at 3.44 GB. |
| `NFKMLXSegFormer` | ships | head-retarget | public | Shipped end to end: mmseg's cross entropy, measured by `run_reference.py segformer_loss`. |
| `NFKMLXSAM` | untrainable | — | internal | facebookresearch/segment-anything at dca509f carries inference and export code only, with no loss and no training script. `NFKMLXSAM2`'s recipe trains the same two-way decoder at a published objective. The release is at support level 3. |
| `NFKMLXU2Net` | ships | full | public | xuebinqin/U-2-Net at ac7e1c8, `u2net_train.py`: the binary cross-entropy of seven maps under Adam 1e-3, over the whole network or the decoder. Both releases are at support level 3 (`u2net`, `u2netp`): their released-weight tests skip by default, and `IK_TEST_RETIRED=1` runs them. |
| `NFKMLXISNet` | ships | full | public | xuebinqin/DIS at b6764e2, `train_valid_inference_main.py`: the binary cross-entropy of six maps under Adam 1e-3, over the whole network or the decoder. The `ISNetGTEncoder` supervision, off in the script, is not ported. |
| `NFKMLXBiRefNet` | ships | head-retarget, full | public | ZhengPeng7/BiRefNet at 0dcc783, `train.py`, `loss.py`, and `config.py`: four maps scored for entropy, overlap, structure, and difference, and three gradient heads, which the training pass builds and loads. The decoder trains over a frozen Swin-v1-L by default; `.everything` is the author's, at the backbone's memory. |
| `NFKMLXRVM` | ships | full | public | PeterL1n/RobustVideoMatting at 53d74c6, `train_loss.py` and `train.py`: a matting step at a reduced size, a step through the guided filter, and a segmentation step, in the four stages of `documentation/training.md`. The repository is GPL-3.0, so the loss is written from the paper's terms and measured against the reference's own step. |
| `NFKMLXMODNet` | ships | full | public | ZHKKKe/MODNet at 28165a4, `src/trainer.py`: `fineTune` is the supervised step over three branches, `adapt` the label-free one. The loader and the trimaps are unpublished, so those are this package's own. |
| `NFKMLXDeepLab` | ships | head-retarget | public | torchvision's `references/segmentation` (v0.23.0): cross-entropy over both heads ignoring label 255, SGD with the auxiliary head at ten times the rate, `PolynomialLR`. Loss, schedule, and one training step measured by `run_reference.py deeplab_loss` and `deeplab_training`. |
| `NFKMLXBiSeNet` | ships | head-retarget | public | CoinCheung/BiSeNet at 6b4b67a, `tools/train_amp.py`: OHEM cross-entropy on all three heads, SGD over `get_params`' four groups, an exponential warm-up into `poly`. Loss, schedule, and one training step measured by `run_reference.py bisenet_loss` and `bisenet_training`. |
| `NFKMLXBiSeNetV2` | ships | full | public | CoinCheung/BiSeNet at c6d7405, `tools/train_amp.py`, the last commit whose pixel-shuffle heads the release fits: OHEM cross-entropy on all five heads, over every weight or the heads alone (`.heads`). One training step measured by `run_reference.py bisenetv2_loss`. |
| `NFKMLXDepthAnything` | ships | full | public | `metric_depth/train.py`'s fine-tune: SiLog within float32 rounding of the reference, every gradient at its float32 floor, over the released relative encoder at 5e-6 and a fresh Sigmoid × `max_depth` head at ten times the rate. The relative release's distillation recipe is not published. |
| `NFKMLXDepthAnything3` | untrainable | — | internal | The repository at 3d835ec carries inference, benchmark, and streaming code only, with no loss and no training script. |
| `NFKMLXTripoSR` | untrainable | — | public | The repository at 107cefd carries inference code only; the paper's rendering loss has no published training script to measure against. `network(weightsURL:configuration:)` is public for an offline recipe. |
| `NFKMLXStableFast3D` | untrainable | — | public | The repository at ff21fc4 carries inference code only; the paper's multi-stage objective (rendering, material, and illumination losses through a differentiable rasterizer) has no published training script to measure against. `network(weightsURL:configuration:)` is public for an offline recipe. |
| `NFKMLXSPAR3D` | untrainable | — | public | The repository at fdc311b carries inference code only; the paper's point diffusion and reconstruction objectives have no published training script to measure against. `pointDiffusionNetwork`, `reconstructionNetwork`, and `estimatorNetwork(weightsURL:configuration:)` are public for an offline recipe. |
| `NFKMLXTrellisTraining` | ships | LoRA | public | The release's `FlowMatchingCFGTrainer` and `SparseFlowMatchingCFGTrainer` objectives on both flows; the structure stage trains from images and meshes (the release's structure encoder, `ss_enc_conv3d_16l8_fp16`); the latent stage from structured latents the release's offline toolkit encodes from 150 rendered views. Both recipes recompute each transformer block in the backward pass (`recomputesBlocksInBackward`), so a LoRA step at rank 16 on the released structure flow peaks within 7.8 GB on a 32 GB machine and one on the released latent flow over 17,111 voxels within 5.7 GB; the loss and gradients equal the plain backward's. `.all` is the reference's full fine-tune. |
| `NFKMLXHi3DGenPipeline` | ships | LoRA | public | Reuses `NFKMLXTrellisTraining`: Stable3DGen at c29f668 carries inference code only, so the objective is TRELLIS's trainers' rectified flow, measured in TRELLIS's objectives record. The structure latents come from TRELLIS-image-large's structure encoder, since the release's structure and mesh decoders are byte-identical to TRELLIS's; the condition comes from `condition(rgba:width:height:)`. The latent flow trains from latents the release's offline toolkit encodes, as for TRELLIS. Each block is recomputed in the backward pass, as for TRELLIS: a LoRA step at rank 16 on the released structure flow peaks within 7.8 GB on a 32 GB machine, and one on the released latent flow over the record's 24,672 voxels within 9.4 GB. `testAStructureFlowFineTunedOnAnImagesConditionReloadsThroughThePipeline` trains the released structure flow one LoRA step on an image's condition, merges, saves, and reloads it through `NFKMLXHi3DGenPipeline(flows:)` with the velocity identical. The customization example (`testExampleFineTuningHi3DGen`) trains the released flow on a mesh's latent, saves it, and builds a backend from it through the fine-tuned-flows factory. `.all` is the full fine-tune. |
| `NFKMLXTripoSGTraining` | ships | LoRA | public | The objective is assembled: MIDI-3D at b6ec9f6 publishes its training pieces, and its `training_step` reads `# coming soon!`. The pieces are MIDI-3D's own: σ = sigmoid of a standard normal, t = 1000 σ, x_σ = (1 − σ) x₀ + σ ε, the target x₀ − ε that the scheduler's step implies, weight 1, the condition dropped to zeros with probability 0.1, AdamW at 5e-5 with weight decay 0.01 at a constant rate, and the gradient norm clipped to 1. `run_reference.py triposg_objective` scores them through MIDI-3D's functions, with two more checks: the released transformer's loss against the reversed target ε − x₀ as a control, and PEFT LoRA gradients and one AdamW step through the released transformer. LoRA trains `to_q`, `to_k`, `to_v`, and `to_out.0` of every attention, the record's PEFT targets, since MIDI-3D publishes no LoRA configuration; `.attentionAndFeedForwardLoRA` adds `ff.net.0.proj` and `ff.net.2`. `.all` is the full fine-tune, offline: the float32 weights, gradients, and AdamW's two moments hold 4 × 5.76 GB before any activation. The autoencoder is untrainable here: no VAE training code, loss, or data pipeline is published, and MIDI-3D freezes it (`vae.requires_grad_(False)`); its encoder makes the latents. DINOv2 stays frozen, so each image's condition is computed once before training. The data path samples a mesh's surface with face normals (`surface(of:count:seed:)`, MIDI-3D's 20,480 points) and encodes it (`NFKMLXTripoSGSurfaceEncoder`). Adapters save in diffusers' layout and reload held beside the released transformer through `NFKMLXTripoSGLoadOptions.adapters` and `backendWithVariant:directoryURL:birefnetWeightsURL:residency:adapterURLs:strengths:error:`; `NFKMLXTripoSGFineTuning` runs the whole path from Objective-C. Each block is recomputed in the backward pass. A LoRA step on the released transformer peaks at 7.97 GB at float32 (24 and 32 GB tiers), 4.63 GB over a bfloat16 base, and 3.90 GB over an 8-bit one (16 GB tier), as the released tests measure them. It also trains under `NFKMLXTrainingEngine` as `triposg/lora` and `triposg-scribble/lora`. |
| `NFKMLXMIDI3DTraining` | ships | LoRA | public | The objective is `NFKMLXTripoSGTraining`'s assembled one over a batch of one scene, since MIDI-3D at b6ec9f6 publishes its training pieces and its `training_step` reads `# coming soon!`. Each object draws its own level and noise; both conditions drop to zeros together for the whole scene with probability 0.1, the zero condition the pipeline's guidance pairs with; and the batch's objects share the scene attention of blocks 8 to 12. `instancesPerStep` pads a short scene with its own objects drawn with replacement, which attend alone, and keeps a random subset of a long one, as MIDI-3D's data module (`padding`, `num_instances_per_batch`) and attention processor train. LoRA trains the attention projections, as TripoSG's recipe does. The released configuration trains the transformer and both image encoders in full (no LoRA configuration is set) under bfloat16 autocast: that is the offline path, past a 32 GB machine for the same reason as TripoSG's `.all`. CLIP's and DINOv2's LoRA (`image_encoder_1_lora_config`, `image_encoder_2_lora_config`) are not shipped: no published configuration names their targets or rank, and each step would run both encoders over every object's 224² and 512² views. The encoders stay frozen, so each scene's conditions are computed once before training. The autoencoder is frozen, as MIDI-3D freezes it; its encoder makes the latents from each object's surface in the scene's frame. Adapters save in diffusers' layout and reload held beside the released transformer through `backendWithDirectoryURL:residency:adapterURLs:strengths:error:`; `NFKMLXMIDI3DFineTuning` runs the whole path from Objective-C. It also trains under `NFKMLXTrainingEngine` as `midi-3d/lora`. |
| `NFKMLXResNetBackbone` | n/a | — | internal | A shared backbone with no objective of its own. |

## Detection and pose

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXTableTransformer` | ships | full | public | The vendored DETR `SetCriterion` behind a Hungarian matcher, measured term by term. The default trains what the reference trains; `.heads` retargets the class and box heads alone. Structure v1.0 is at support level 3: its seam test skips by default, and v1.1-all carries the backend tests and the loss. |
| `NFKMLXGroundedSegmentation` | n/a | — | public | A composition with no objective of its own: MIDI-3D's `scripts/grounding_sam.py` runs the released Grounding DINO and SAM ViT-B and trains neither. The detector customizes through its own recipe, and `segmentationWithDetectorDirectoryURL:detectorWeightsURL:segmenterDirectoryURL:error:` holds the weights that recipe saved. SAM ViT-B is untrainable (`NFKMLXSAM`'s row). |
| `NFKMLXGroundingDINO` | ships | full | public | transformers' current `GroundingDinoForObjectDetectionLoss` (after PR #31828: label maps, the text mask, the selected proposals' terms, `loss_ce` weighted 2), matched term by term with the matches and gradients; the paper's Table 8 AdamW groups and clipping. Inference parity stays on transformers 4.45.2. Dropout and the fusion drop-path are not applied. |
| `NFKMLXYOLO` | ships | full | public | ultralytics' `v8DetectionLoss`, `optimizer=auto`, schedule, and `ModelEMA`, each matched; the class retarget transfers shapes alike. |
| `NFKMLXYOLOGenerations` | ships | full | public | YOLOv8's recipe, with `E2ELoss` for the v10 and YOLO26 end-to-end heads, matched on both. |
| `NFKMLXRTDetr` | ships | full | public | The original repository's criterion, denoising queries, and each release's configuration (freezing, AdamW groups, v2's warm-up), all eight releases matched; the class retarget transfers shapes alike. The v1 releases are at support level 3: their released-weight tests skip by default, and v2's released-weight tests, the loss, the training forward, and all eight training setups keep running. |
| `NFKMLXRFDetr` | ships | head-retarget or full | public | roboflow/rf-detr at 42e92b9, the `rfdetr` package: `SetCriterion` and `HungarianMatcher` over all thirteen query groups, its AdamW groups, gradient bound, augmentation, and moving average. `.allButTheBackbone` holds the DINOv2 backbone. The five sizes build for your own classes. |
| `NFKMLXRFDetrSegmentationNet` | ships | head-retarget or full | public | The detector's recipe with the package's mask terms, a cross-entropy and a dice term over points sampled from each matched mask. The seven released sizes share it. |
| `NFKMLXPose` | ships | full, head-retarget | public | microsoft/human-pose-estimation.pytorch at 49f3f44: half the visibility-weighted heatmap MSE, Adam at 1e-3, steps at 90 and 120 of 140 epochs. One step on a small random network measured by `run_reference.py pose_loss`. The factor of 0.5 is this repository's; the released weights are mmpose's, whose loss omits it. |
| `NFKMLXVitPose` | ships | full, head-retarget | public | ViTAE-Transformer/ViTPose at c050ed2: the visibility-weighted heatmap MSE, AdamW at 5e-4 with a layer decay of 0.75, stochastic depth to 0.3, and a clip at 1. One step on both releases measured by the same record. |
| `NFKMLXRetinaFace` | ships | full | public | biubug6/Pytorch_Retinaface's `MultiBoxLoss` over `match`, every prior's label equal and the terms within 3e-7, with `train.py`'s SGD at 1e-3 and its step schedule. facexlib ships the same network. |

## Image restoration

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXZeroDCE` | ships | zero-reference | public | Four `Myloss.py` losses measured by `run_reference.py zero_dce_losses`. |
| `NFKMLXNAFNet` | ships | full | public | basicsr's `PSNRLoss`, AdamW with the 0.01 clip, and the cosine schedule, one recipe per release's option file, measured by `run_reference.py nafnet_training` on the SIDD width-32 release. |
| `NFKMLXStyleTransfer` | ships | full | public | `neural_style.py train`'s VGG-16 content and Gram style terms and its Adam, from scratch, measured by `run_reference.py style_transfer_training` in float64 at a fresh and a trained state and in float32 at the trained one. |
| `NFKMLXAdaIN` | ships | full (decoder) | public | `train.py`'s content and per-channel statistics terms over the frozen VGG-19 encoder, its Adam and inverse decay, and its random crop, measured by `run_reference.py adain_training` on the released VGG and decoder. |
| `NFKMLXZeroDCEPlus` | ships | zero-reference | public | `lowlight_train.py`'s four `Myloss.py` losses with smoothness at 1600 over the shared curve map, its Adam, and the clip at 0.1, at the script's scale factor 1 and the released 12, measured by `run_reference.py zero_dce_plus_training`. |
| `NFKMLXSwinIR` | ships / offline (adversarial stage) | full | public | cszn/KAIR at fc1732f, `options/swinir`: L1, Adam at 1e-4, stochastic depth rising to 0.1, and a rate that halves. One step on the classical ×2 release measured by `run_reference.py super_resolution_loss` in float64. The two real-world releases are GANs whose discriminator is not ported, so the recipe gives them their first stage's L1 alone. |
| `NFKMLXHAT` | ships / offline (adversarial stage) | full | public | XPixelGroup/HAT at 1638a9a, `options/train`: L1, Adam at the fine-tune rate of 1e-5, the same stochastic depth and halving. One step on HAT-L measured by the same record; 16 gradients under 1e-10 of the largest are held to the reference's float32 step (the model's entry). `.realWorld` carries an adversarial recipe, whose discriminator is not ported. |
| `NFKMLXRealESRGAN` | offline | — | internal | The generator alone is ported. The published recipe adds a discriminator no file here holds. |
| `NFKMLXLaMa` | offline | — | internal | big-lama pairs the FFC-ResNet generator with an adversarial discriminator and a perceptual network. |
| `NFKMLXCodeFormer` | offline | — | internal | The staged reference recipe needs a discriminator and a codebook-learning stage. |
| `NFKMLXColorizer` | ships | full | public | ECCV-16: the `caffe` branch's 313-bin cross-entropy rebalanced by `prior_probs.npy` and its Adam, every gradient at its float32 floor with one ReLU tie pinned. SIGGRAPH-17 (`NFKMLXSiggraphColorizer`): colorization-pytorch's regression phase, 10× L1 over its random hints, gradients within twice the reference's float32 distance from float64. |
| `NFKMLXDDColor` | offline | — | internal | `train_ddcolor.yml` trains against a `DynamicUNetDiscriminator` at GAN weight 1.0, and no release holds its weights. |

## Video

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXVJEPA2` | ships | probe | public | `evals/video_classification_frozen` freezes the encoder and trains the attentive pooler and classifier. |
| `NFKMLXCosmosTokenizer` | ships | full | public | cosmos-predict1's post-training objective, with `.everything` and `.decoder` policies. |
| `NFKMLXRIFE` | untrainable | — | internal | hzwer/ECCV2022-RIFE at 5d8adbd trains the paper's network and names HDv3 only in its inference scripts, with no HDv3 network or trainer. `NFKMLXRIFEv4`'s recipe covers frame interpolation. The release is at support level 3 (`rife`): its released-weight tests skip by default, and `IK_TEST_RETIRED=1` runs them. |
| `NFKMLXRAFT` | ships | full | public | princeton-vl/RAFT at 2888e15, `train.py`: `sequence_loss` over every update, and the four stages of `train_standard.sh`. It needs frame pairs with a known motion, and the correlation volume bounds the crop size. The two augmentors draw the resizing, the jitter, the gray patches, and a sparse field's own resizing at the Sintel stage's ranges. |
| `NFKMLXVideoSR` | ships | full | public | open-mmlab/mmagic at 0a560bb, `configs/basicvsr/basicvsr_2xb4_reds4.py`: the Charbonnier loss over every frame, Adam, and the flow network at an eighth of the rate. `.propagation` holds the flow network, as the reference's first stage does. Memory grows with the clip's length, and the backward pass recomputes each propagation step. |
| `NFKMLXWanAnimate` | ships | LoRA | public | DiffSynth-Studio's Animate 2 recipe: LoRA on the blocks' self-attention query, key, and value, both passes in one forward with the reference image's latent noised in the loss, its sampler and AdamW, over a float or packed base (QLoRA); objective and gradients held to DiffSynth's own model (`wan_animate_lora_diffsynth`, its flex attention evaluated densely). The adapters save in DiffSynth's layout and load through `NFKMLXWanLoRA`. Each block's reference and generation passes are recomputed in the backward as the recipe's `--use_gradient_checkpointing` does: at the release's geometry over a 13-frame 640 × 352 clip a recomputed block adds 1.258 GB to a step and a plain one 15.825 GB; the 40-block release's step is unmeasured. |
| `NFKMLXWanFunGenerator` | ships | LoRA | public | The six Wan 2.2 Fun releases. A14B experts train as DiffSynth-Studio's Fun scripts do (`diffSynthPreset(expert:)`: its shift-5 table on the expert's side of 0.358, `q,k,v,o,ffn.0,ffn.2`); the 5B releases as VideoX-Fun's `train_control_lora` does (`NFKMLXWanTrainingPreset.videoXFun`: a uniform index over the scheduler's table, errors past 50 dropped, `q,k,v,ffn.0,ffn.2` at rank 64 alpha 32, the 5B latent-mask blend and per-token timesteps). The example carries the release's conditions (control, mask, masked latents, reference latent, camera), built by the generator's own encoders; prediction, loss, and gradients held to each trainer's own code (`wan_fun_lora_diffsynth`, `wan_fun_lora_videoxfun`); train, save, and reload through the factory for both. A 14B expert trains over a packed base (QLoRA); a step's activation memory at the released geometry is unmeasured. |
| `NFKMLXWanFunGenerator` (VACE-Fun A14B) | ships | LoRA | public | Wan 2.2 VACE-Fun A14B experts as DiffSynth-Studio's `Wan2.2-VACE-Fun-A14B.sh` trains them (`vaceDiffSynthPreset(expert:)`: the shift-5 table on the expert's side of 0.358, `q,k,v,o,ffn.0,ffn.2` of the VACE blocks alone, `--lora_base_model vace`). The example (`trainingExample(video:prompt:vace:)`) leads the clip's latents with each subject image's and carries the 96-channel VACE context, built by the generator's own encoders; prediction, loss, and gradients held to DiffSynth's own `VaceWanModel` (`wan_vace_fun_lora_diffsynth`); train, save, and reload through the factory. An expert trains over a packed base (QLoRA). |
| `NFKMLXWanS2VGenerator` | ships | LoRA | public | Wan 2.2 S2V-14B as DiffSynth-Studio's `Wan2.2-S2V-14B.sh` trains it (`diffSynthPreset`: its shift-5 table, `q,k,v,o,ffn.0,ffn.2` at rank 32, which also reach the audio injector's attentions). The example (`trainingExample(video:prompt:audio:pose:)`) keeps the clip's first frame clean as the reference and out of the loss, reads the speech's first segment of buckets, drops the blank motion clip, and carries a pose video's latents, built by the generator's own encoders; prediction, loss, and gradients held to DiffSynth's own `model_fn_wans2v` (`wan_s2v_lora_diffsynth`); train, save (DiffSynth's layout), and reload through the factory. The transformer trains over a packed base (QLoRA); a step's activation memory at the released geometry is unmeasured. |
| `NFKMLXWanDancerGenerator` | ships | LoRA | public | Wan-Dancer-14B as DiffSynth-Studio's own `Wan-Dancer-14B-local.sh` and `-global.sh` train it (`diffSynthPreset`: its shift-5 table, `q,k,v,o,ffn.0,ffn.2` at rank 32, which also reach the music injectors' attentions), each stage on its own transformer file. The example (`trainingExample(video:prompt:clip:)`) carries the clip's latents, its keyframe condition, both CLIP feature sets, its music, and its frame rate, built by the generator's own encoders, the music encoder reading one span as DiffSynth trains it without sequence parallelism; prediction, loss, and gradients held to DiffSynth's own WanToDance `model_fn_wan_video` (`wan_dancer_lora_diffsynth`, both stages); train, save (DiffSynth's layout), and reload through the factory and `addAdapter(at:scale:global:)`. The transformer trains over a packed base (QLoRA); a step's activation memory at the released geometry is unmeasured. |
| `NFKMLXSkyReelsV2Generator` | ships | LoRA | public | SkyReels publishes no trainer, so the recipe is finetrainers' Wan LoRA (`finetrainersPreset`: its logit-normal draw, the attention projections at rank and alpha 32) over SkyReels' own forward and the clip's frame-rate class. The example (`trainingExample(video:prompt:framesPerSecond:preset:)`) carries the clip's latents, its prompt features, and its frame-rate class, built by the generator's own encoders; prediction, loss, and gradients held to finetrainers' `WanModelSpecification.forward` over the test-dev's own `SkyReelsV2Transformer3DModel` (`skyreels_v2_lora_finetrainers`); train, save (finetrainers' layout), and reload through the factory and `addAdapter(at:scale:)`. The per-frame noise levels SkyReels' own training draws have no published recipe to follow. |
| `NFKMLXSelfForcingGenerator` | ships | full | public | The official DMD distillation (`trainer/distillation.py`, `model/dmd.py`, `pipeline/self_forcing_training.py`) through `distill(generator:critic:teacher:prompts:negativePrompt:configuration:steps:draws:ema:observer:)`: a critic from Wan 2.1 T2V 1.3B on every iteration, the generator on every fifth, each through `NFKMLXFineTune.run` under the trainer's AdamW, clip, and EMA; the rollout's exit step, score timesteps, and noises drawn in the reference's order, a generator update whose exit is not the first leaving the text embedding and cross-attention keys and values untouched as the reference's cached cross-attention does. Held to the official trainer over seven iterations (`self_forcing_dmd`); train, save (the reference's checkpoint names), and reload through `generator(checkpointURL:baseDirectoryURL:residency:precision:quantizationBits:)`. The teacher at the released 14B and the critic at 1.3B make a step's memory at the released geometry several tens of gigabytes, unmeasured. |
| `NFKMLXKreaRealtimeGenerator` | ships | LoRA | public | Krea Realtime 14B as DiffSynth-Studio's `lora/krea-realtime-video.sh` trains it, as a Wan 2.1 transformer over whole clips (`diffSynthPreset`: its shift-5 table, `q,k,v,o,ffn.0,ffn.2` at rank 32). The example (`trainingExample(video:prompt:)`) carries the clip's latents and its prompt features, built by the generator's own encoders; prediction, loss, and gradients held to DiffSynth's own `model_fn_wan_video` over its `WanModel` loaded from the single file (`krea_rt_lora_diffsynth`); train, save (DiffSynth's layout), and reload through the factory and `addAdapter(at:scale:)`. Krea's own Self-Forcing training code is CC BY-NC-SA 4.0 and is not the reference. The transformer trains over a packed base (QLoRA); a step's activation memory at the released geometry is unmeasured. |
| `NFKMLXSkyReelsV3ReferenceGenerator` | ships | LoRA | public | SkyReels publishes no V3 training code and no community trainer reads a V3 release, so the recipe is finetrainers' Wan LoRA (`finetrainersPreset`) over the release's transformer, diffusers' Wan 2.1 `WanTransformer3DModel` under SkyReels' class name, whose objective `wan_lora_finetrainers` holds. The example (`trainingExample(video:prompt:preset:)`) carries the clip's latents and its prompt features, built by the generator's own encoders; the clips train without reference frames, since no published recipe defines the loss over them. Train, save (finetrainers' layout), and reload through the factory and `addAdapter(at:scale:)`. |
| `NFKMLXSkyReelsV3ExtensionGenerator` | ships | LoRA | public | SkyReels publishes no V3 training code, so the recipe is DiffSynth-Studio's Wan 2.1 LoRA (`diffSynthPreset`: its shift-5 table, `q,k,v,o,ffn.0,ffn.2` at rank 32) over either transformer, each the original Wan `WanModel` that DiffSynth trains under the original names, whose objective `wan_lora_diffsynth` holds. The example (`trainingExample(video:prompt:mode:)`) carries the clip's latents and its prompt features, built by the generator's own encoders; the clips train without condition frames, since no published recipe defines the loss over them. Train, save (DiffSynth's layout), and reload through the factory and `addAdapter(at:scale:mode:)`, for each transformer. |
| `NFKMLXSkyReelsV3AvatarGenerator` | ships | LoRA | public | SkyReels publishes no V3 training code, so the recipe is DiffSynth-Studio's Wan 2.1 LoRA (`diffSynthPreset`: its shift-5 table, `q,k,v,o,ffn.0,ffn.2` at rank 32) over the transformer's own forward, whose objective `wan_lora_diffsynth` holds for the original Wan `WanModel` the transformer extends with an audio cross-attention (left untrained, as peft's name match reaches none of its layers). The example (`trainingExample(video:prompt:speech:)`) carries the clip's latents, its first frame's condition and CLIP features, its speech windows, and its prompt features, built by the generator's own encoders. Train, save (DiffSynth's layout), and reload through the factory and `addAdapter(at:scale:)`. |
| `NFKMLXRIFEv4` | ships | full | public | The v4.15 training code Practical-RIFE links: VGG-19 perceptual minus 0.1 SSIM, the encoder-feature and L1 terms, a teacher blended from the blocks' own flows, AdamW. Every gradient at its float32 floor; the update within float32 rounding with Adam's first-step sign ties pinned. |
| `NFKMLXVideoBackend` | untrainable | — | n/a | The AVFoundation decode and encode layer holds no parameters. |

## Text to speech

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXChatterbox` | ships (T3) / offline (HiFT) | LoRA | public | Resemble AI publishes no training script. The T3's objective scores each next speech code, the pairing its own synthesis reads, where resemble-ai/chatterbox at ab55923c's `T3.loss` scores each code against itself over the wrong axis. LoRA on the decoder's queries and values, and a merged release directory the same factories load. The HiFT vocoder trains against a discriminator. |
| `NFKMLXNeuralG2P` | ships | full | public | This package's own compact encoder-decoder, with no reference to measure against: the cross-entropy of each phoneme under teacher forcing over a lexicon in CMUdict's format. It also trains under `NFKMLXTrainingEngine` as `fastspeech2-voice/pronunciation`. |
| `NFKMLXTTS` | ships (acoustic) / offline (vocoder) | full | public | espnet/espnet at f47519e: `FastSpeech2Loss` and the settings of `finetune_fastspeech2.yaml`, on the FastSpeech2 conformer. The caller brings the durations from a forced aligner and a pitch track. The released postnet passes nothing and cannot train. The vocoder's discriminators are in jik876's `models.py`. |
| `NFKMLXQwen3TTS` | ships | full | public | The reference's `finetuning/sft_12hz.py` speaker recipe over a Base release (AdamW at 2e-5, weight decay 0.01, four utterances an update, clipped at 1, the speaker encoder frozen), its utterance layout from `finetuning/dataset.py`, through `fineTune(_:examples:steps:…)`. The objective pairs logits and labels as generation does where the script at `022e286b` shifts both losses twice, feeds the code predictor the hidden state one position late, and skips `text_projection`; held to the reference's own modules by `run_reference.py qwen3tts_loss`. `saveCustomVoice` writes the script's CustomVoice release, which reloads through `network(directoryURL:)` and `backendWithDirectoryURL:error:`. The 12 Hz speech tokenizer trains adversarially and is the discriminator case. |
| `NFKMLXKokoro` | offline | — | public | The iSTFTNet decoder trains adversarially under StyleTTS2 and the vendored reference is inference-only. |

## Speech restoration

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXGTCRN` | ships | full | public | The repo's `HybridLoss`, matched exactly by `run_reference.py gtcrn_loss`, over 48.2K parameters. |
| `NFKMLXSGMSE` | ships | full | public | sp-uhh/sgmse at 1961cf4, `ScoreModel._step`: denoising score matching under Adam, with the weights' moving average. `train.py` has no discriminator. |
| `NFKMLXStoRM` | ships | full | public | sp-uhh/storm at 257e963, `StochasticRegenerationModel._step`: half the predictor's squared error and half the score network's, with no adversary in either role. Measured on random weights, since the combined checkpoints are on Google Drive alone. |
| `NFKMLXDeepFilterNet` | ships | full | public | Rikorose/DeepFilterNet at 7b14b89, `df/loss.py` under the release's `config.ini`: the multi-resolution spectral loss and the local-SNR loss, the only two terms it turns on, with no discriminator. The random filters, the resampling, and the room simulation of its loader are not ported. |
| `NFKMLXNUWave2` | ships | full | public | `NuWave2.common_step`'s noise-prediction L1, measured on the official checkpoint by `run_reference.py nuwave2_loss`. |
| `NFKMLXMPSENet` | offline | — | internal | `train.py` builds a `MetricDiscriminator` and the release ships only the generator half. |
| `NFKMLXResembleEnhance` | offline | — | internal | `enhancer/train.py` defines `load_D` over a discriminator the released shard does not carry. |
| `NFKMLXMetricGANPlus` | offline | — | internal | The learned metric is the whole training signal. |
| `NFKMLXCMGAN` | offline | — | internal | The discriminator is a training device the release omits. |
| `NFKMLXMossFormer2SRNet` | offline | — | internal | The reference's generator ships three discriminators and a feature loss. |
| `NFKMLXApollo` | offline | — | internal | `apollo.yaml` configures a frequency discriminator and a second optimizer. |
| `NFKMLXMossFormer2SENet` | ships | full | public | `psm_loss` within 1.2e-6 relative on the release, gradients within 2.2e-5, with the loader's features and dither, the reference's dropout, and `train.py`'s Adam at 5e-4. No discriminator. |
| `NFKMLXFRCRN` | ships | full | public | `loss_frcrn_se_16k` within 1.1e-6 relative on the release, with `train.py`'s L2 Adam at 1e-3 and clip 10. Staged batch statistics hold the release's gradients within 3.2e-3 of float64 on either device, where the reference's float32 lands 1.2% to 1.9% away, and within 2.4e-5 with float64's activation sides pinned. No discriminator. |
| `NFKMLXVoiceRestore` | untrainable | — | internal | skirdey/voicerestore publishes no training code, and the class defines no loss. |

## Source separation

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXDemucs` | ships | full | public | The `v2` branch's `train.py`: L1 against the stems trimmed to the unpadded estimate, its augmentations, and Adam at 3e-4, measured by `run_reference.py demucs_training` on the release. |
| `NFKMLXHTDemucs` | ships | full | public | demucs 4.0.1's `solver.py` through both branches, with the base and `htdemucs_ft` recipes the releases record, measured by `run_reference.py htdemucs_training` on `htdemucs_ft`'s drums model. 42M parameters, an 81 MB release. |
| `NFKMLXConvTasNet` | ships | full | public | asteroid v0.5.2's `PITLossWrapper(pairwise_neg_sisdr)`, matched by `run_reference.py convtasnet_loss`. 5M parameters. |
| `NFKMLXDenoiser` | ships | full | public | `denoiser/solver.py`'s L1 within 1e-6 on the released dns48 and its gradients within 1.2e-5, with the STFT term, the four augmentations, and `train.py`'s Adam at 3e-4. No discriminator. |

## Audio codecs and music

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXDAC` | offline | — | internal | The installed package ships `discriminator.py` and a `GANLoss`. |
| `NFKMLXBigVGAN` | offline | — | public net | Multi-resolution and multi-period discriminators, with no inference weights shipped for them. |
| `NFKMLXMimi` | offline | — | public net | The codec trains adversarially against discriminators the release does not ship. |
| `NFKMLXMusic3` | offline | — | internal | The 16 GiB language model and the 9.7 GB transformer exceed a 32 GB working set, so the stack runs staged. |
| `NFKMLXSNAC` | untrainable | — | internal | hubertsiuzdak/snac is inference only, and its quantizer returns no commitment or codebook loss. |
| `NFKMLXStableAudioDiTNet` / `NFKMLXStableAudioProjectionNet` | ships | LoRA | public | stable-audio-tools' own `lora_config`: every linear layer of the transformer and of the seconds conditioners, t5-base outside them, at rank 8. The frozen 1.05B transformer holds at float32 on a device. The release's `v` objective and AdamW under `InverseLR`, the loss and gradients measured by `run_reference.py stable_audio_loss`. |
| `NFKMLXOobleckAutoencoderNet` | offline | — | public | The autoencoder trains adversarially against discriminators the release does not ship. |

## Stable Diffusion and the diffusion seam

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXSDUNet` / `NFKMLXSDAutoencoder` | ships (UNet) / offline (autoencoder) | LoRA | public | diffusers at 6edb1d8, `train_text_to_image_lora.py` and `train_dreambooth_inpaint_lora.py`: LoRA on the query, key, value, and output projections of every attention in the UNet, for 1.5, 2.1, and 1.5 Inpainting, with a resumed run's draws continued. The recipe holds the autoencoder frozen, and its own trainer needs a discriminator. |
| `NFKMLXSDPipeline` | ships | LoRA | public | The UNet's recipe through the pipeline that owns it, prompts and pictures in and an adapter file out. |
| `NFKMLXStableDiffusionInpaint` | ships | LoRA | public | The SD 1.5 UNet at nine input channels, trained by `NFKMLXTextToImage.fineTune` as diffusers' `train_dreambooth_inpaint_lora.py` (6edb1d8) does, its `random_mask` included. The script's prior preservation and its text tower's adapters are not ported. |
| `NFKMLXTextToImage` | ships | LoRA | public | SD 1.5 and SD 2.1: diffusers' `train_text_to_image_lora.py` at 6edb1d8, rank 4 on every attention's projections, the noise or the velocity, with its Min-SNR weights and noise offset. SD 2.1's released weights are not trained in a test. SD 1.5 also trains under `NFKMLXTrainingEngine` as `stable-diffusion-v1-5/lora`, over images of mixed proportions. `.sdxl` and `.sdxlTurbo` are offline on SDXL's grounds. `.sdxlLightning` and `.latentConsistency15` are offline: each is a distillation whose objective needs the teacher UNet (adversarial for Lightning, consistency for LCM), which no recipe here describes. A released LoRA merged through `NFKMLXSDLoRA` is inference, not training. |
| `NFKMLXIPAdapter` | ships | LoRA (adapter) | public | tencent-ailab/IP-Adapter at 62e4af9, `tutorial_train.py`: the projection and `to_k_ip` / `to_v_ip` over a frozen UNet, on Stable Diffusion 1.5. The Plus, FaceID, and SDXL adapters are not ported. |
| `NFKMLXSDTextEncoderNet` | offline | — | public | Its reference objective is CLIP's contrastive loss, which needs the large batch of negatives. |
| `NFKMLXMarigold` / `NFKMLXSDUpscaler` | ships | LoRA, full | public | prs-eth/Marigold at 2bfbdea (`marigold_depth_trainer.py`) and Stability-AI/stablediffusion at cf1d67a (`LatentUpscaleDiffusion`). Both authors train the whole UNet, which `.everything` does; LoRA on the UNet is the default and fits a device. The published upscaler code does not say how its small pictures were made, so the reader's bicubic reduction is this port's. |
| `NFKMLXStableNormal` | untrainable | — | public | hugoycj/StableNormal at 1b7203c publishes inference scripts only and no YOSO training code, so no objective exists to measure against. `NFKMLXStableNormalNet` stays a public network builder. |
| `NFKMLXTAESD` | untrainable | — | internal | madebyollin/taesd publishes the network and its weights only. |
| `NFKMLXSDPromptTokenizer` | untrainable | — | n/a | A tokenizer carries no parameters. |
| `NFKMLXDiffusionBackend` | untrainable | — | n/a | The seam holds no weights. The model arrives as the consumer's closures. |

## Transformer generation

A transformer in this class that ships a recipe trains LoRA adapters over a frozen base. For one that is
offline, the residual or the velocity objective is known, and the working set is what rules it out.

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXSANATransformerNet` | ships | LoRA | public | NVlabs/Sana at edd85c3, `train_scripts/train_dreambooth_lora_sana.py`: LoRA on `to_q`/`to_k`/`to_v` of both attentions, uniform noise levels at shift 1, the velocity target, and AdamW with the norm clipped, over a tiny random network (`sana_lora_loss`). The released 600M transformer is held to diffusers by `sana_release`, whose table is the one the trainer reads. Each block is recomputed in the backward pass. |
| `NFKMLXLTXTransformer` | ships | LoRA | public | Lightricks' LTX-Video-Trainer recipe (`ltxv_2b_lora.yaml`, `LTXV_2B_0.9.0`): LoRA rank 32 on `to_q`/`to_k`/`to_v`/`to_out.0` of both attentions, over the float32 release or a 4/8-bit base (QLoRA), the trainer's shifted logit-normal sampler, integer per-token timesteps, masked MSE, and AdamW at 2e-4. The objective, gradients, and saved file are held to the trainer's own code (`ltxv_loss`). On the released transformer, a 49-frame 512×320 step peaks at 9.92 GB at float32 and 3.58 GB at 4 bits, about 5 s a step, with each block recomputed in the backward pass. The release is at support level 3: this step skips by default, and `IK_TEST_RETIRED=1` runs it. |
| `NFKMLXLTX2TransformerNet` | ships | LoRA | public | Lightricks' `ltx-trainer` recipe: LoRA on `to_q`/`to_k`/`to_v`/`to_out.0` of all six attentions, over a float or 4/8-bit base (QLoRA, `NFKMLXQuantizedLoRALinear`), the trainer's own sampler, objective, and AdamW. The objective is held to `ltx_core`'s model under peft (`ltx2_loss`). On the released `transformer_full/` at 4 bits a 32 GB machine trains it: build 11.3 GB, step peak 17.5 GB, 36–61 s a step for a 49-frame 512×320 clip, with each block recomputed in the backward pass as the trainer's recipes do. LTX-2.3's distilled 1.1 transformer builds from its single file through `network(directoryURL:variant:quantizationBits:quantizationGroupSize:)` (`.ltx23Distilled11`), whole or packed, for the same recipe; the trainer fine-tunes the checkpoint it is pointed at. |
| `NFKMLXLTX2ConnectorsNet` | offline | — | public | 3.2B; the trainer holds it frozen and trains only through the transformer it conditions. |
| `NFKMLXLTX2VideoDecoderNet`, `NFKMLXLTX2AudioDecoderNet`, `NFKMLXLTX2VideoEncoderNet`, `NFKMLXLTX2AudioEncoderNet` | untrainable | — | public | Lightricks publishes no autoencoder training code; `ltx-trainer` freezes both autoencoders and encodes its data through them, which the encoders do here (`trainingExample`). |
| `NFKMLXLTX2DurationHeadNet` | untrainable | — | public | Neither diffusers nor Lightricks/LTX-2 publishes the head's training code; diffusers notes it was trained in JAX. |
| `NFKMLXLTX2PromptEnhancer` | offline | — | public | The enhancer is a Gemma 4 E2B, whose row (`NFKMLXGemmaLanguage`) rules it out on the per-layer embedding. |
| `NFKMLXLTX2VocoderNet` | offline | — | public | The objective is adversarial, and the release ships the two generators and the STFT bases (1227 tensors) with no discriminator. |
| `NFKMLXLTX2DiffusionDecoderNet`, `NFKMLXLTX2LatentUpsamplerNet` | untrainable | — | public | Lightricks/LTX-2's `ltx-trainer` trains transformer LoRAs only and diffusers defines no objective for either; neither names a loss, a noise schedule for the decoder's stage 5, or the upsamplers' pairing of low- and high-resolution latents. |
| `NFKMLXT5Encoder` | offline | — | internal | T5-XXL is ~19 GB at float32, the memory crux of the LTX pipeline. |
| `NFKMLXZImageTransformerNet` | offline | — | partial | 6B, past the working set at the released precision. |
| `NFKMLXWanTransformerNet` | ships | LoRA | public | Three community trainers' recipes, chosen by `NFKMLXWanTrainingPreset`: finetrainers (the attention projections, a logit-normal draw over the unshifted table, the posterior sampled), DiffSynth-Studio (the attention and feed-forward projections, a uniform index over the shift-5 table with its Gaussian loss weight), and musubi-tuner (every block linear layer, `shift` sampling at 3). Each trainer's draws, objective, adapter gradients, and saved file are held to its own code (`wan_lora_finetrainers`, `wan_lora_diffsynth`, `wan_lora_musubi`), and the adapters save in its layout. Wan 2.2 A14B's experts each train over their side of the boundary, as DiffSynth-Studio's scripts set it (`diffSynth(expert:imageToVideo:)`, `wan_lora_diffsynth_experts`), an I2V example carrying its first frame's condition. Wan-Video publishes no training code. Wan 2.1 T2V 1.3B holds unpacked; the 14B releases take the packed-base LoRA the Animate row describes, and a training step's activation memory is unmeasured on a device. |
| `NFKMLXQwenImageNet` | offline | — | public | 7.1B is 14 GB at bfloat16 before activations, and the backward pass holds thirty-two blocks of them. |
| `NFKMLXSD3TransformerNet` | offline | — | public | The presets are 2B, 2.5B, and 8B. |
| `NFKMLXFluxTransformerNet` | offline | — | public | ~24 GB resident for the 12B transformer. |
| `NFKMLXFlux2TransformerNet` | offline | — | public | The smallest release is 3.88B and `[dev]` is 32B. |
| `NFKMLXFlux3TransformerNet` | ships | LoRA | public | diffusers' DreamBooth LoRA trainer for FLUX 3 Image Klein (`train_dreambooth_lora_flux3_klein.py`), on the base release: LoRA rank 4 alpha 4 with Gaussian initialization on `to_q`/`to_k`/`to_v`/`to_out.0`/`ff.linear_in`/`ff.linear_out` of every per-mode, text, and single block, a uniform index into the static shift-6.93 table, the timestep passed as σ, the velocity target, an unweighted MSE averaged per example, and AdamW at 1e-4 with weight decay 1e-4 and a gradient norm of 1, over a float or 4/8-bit base (QLoRA). The sampler table, prediction, loss, adapter gradients, and saved file are held to the trainer's own helpers and save call (`flux3_lora`); train, save, and reload through the factory's `adapterURLs`. Each block can be recomputed in the backward pass (`recomputesBlocksInBackward`). The distilled flow-map release has no published objective and refuses the recipe. A step on the released base peaks at 13.75 GB (512 px) and 16.75 GB (1024 px) at bfloat16, and 5.02 GB (512 px) and 8.33 GB (1024 px) over a 4-bit base. |
| `NFKMLXFlux3PromptUpsampling` | offline | — | public | The upsampler is a Qwen3.5 9B, past the working set for a backward pass at its released precision; BFL publishes no training code for it. |
| `NFKMLXSD3ControlNetNet` | offline | — | public | Its zero-initialized residuals take their gradient through the frozen 2B to 8B base. |
| `NFKMLXFluxControlNetNet` | offline | — | public | The same residual gradient through the frozen 12B FLUX.1 transformer. |
| `NFKMLXLTXPipeline`, `NFKMLXLTX2Pipeline`, `NFKMLXLTX2DFR`, `NFKMLXSD3Pipeline`, `NFKMLXFluxPipeline`, `NFKMLXQwenImagePipeline`, `NFKMLXFlux` | offline | — | mixed | The glue holds no weights of its own and inherits its transformer's working set. |
| `NFKMLXQwenImageVAE` | untrainable | — | public | No autoencoder training code in QwenLM/Qwen-Image or either release. The same holds for `NFKMLXWanVideoVAENet` (Wan 2.1 and 2.2 define no objective) and `NFKMLXDCAutoencoderNet` (DC-Gen's trainer leaves `forward_train` unimplemented; a DC-Gen commit that implements it reopens this); `NFKMLXFlux2LatentCodec` holds no learnable parameter. |
| `NFKMLXLTXVideoVAE` | untrainable | — | internal | Lightricks/LTX-Video publishes no autoencoder training code; its only backward pass through the autoencoder is a smoke test on random input, and LTX-Video-Trainer freezes the autoencoder. |
| `NFKMLXFlowMatchScheduler`, `NFKMLXDPMSolverScheduler`, `NFKMLXUniPCScheduler` | untrainable | — | n/a | Value types with no parameters. |

## Language

Size is the deciding variable here, and the line falls at 4B, which the entries measure as the
largest size this machine holds at float32.

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXGraniteHybrid` | ships | LoRA | public | The reference's `labels=` loss within 1e-3. The 1B release fits float32. |
| `NFKMLXNemotronH` | ships | LoRA | public | Matches within 1e-3. The recipe serves both releases, the 9B at ~17.8 GB bfloat16 and Nemotron 3 Nano 4B at ~7.9 GB, and takes no `precision:` argument. |
| `NFKMLXLanguage` (dense) | ships to 4B, offline above | LoRA | public | The `labels=` loss of `Qwen3ForCausalLM` within 1e-5, prompt masked and not, and through the forward on the reference's weights. LoRA on `q_proj` and `v_proj`, PEFT's default. A 4B release is ~16 GB at float32. |
| `NFKMLXHybridLanguage` | ships at 2B and 4B, offline at 27B | LoRA | public | The `labels=` loss of `Qwen3_5ForCausalLM` within 1e-5. LoRA on Open-Jev's released target set, attention and recurrence projections. Qwen3.8-27B is ~54 GB. |
| `NFKMLXGemma2Net` | ships at 2B, offline at 9B and 27B | LoRA | public | The Gemma cookbook's `[Gemma_2]Finetune_with_LORA.ipynb` at 51a01b8: LoRA on the attention projections under transformers' own loss, over float32 or bfloat16 weights where the notebook holds them in 4-bit NF4. `NFKMLXGemma2` runs and trains the release; `NFKMLXGemma2Net` stays the caption encoder. |
| `NFKMLXLanguage` (mixture of experts) | offline | — | public | LoRA adapts `Linear` only and never the expert switch layers. gpt-oss's experts stay MXFP4-packed at load. |
| `NFKMLXEagle3Draft` (EAGLE-3 and P-EAGLE drafts) | ships | full | public | speculators 0.10.0's three-step `kl_div` objective against a frozen target (loss 1.5056667 vs 1.5056664, gradients within relative 1.62e-6); its P-EAGLE objective over conditional-on-distribution rows (loss 1.4653606 vs 1.4653603, gradients within relative 1.46e-6), `mask_hidden` trained; `torch.optim.Muon` within relative 1.43e-6. The embedding and `lm_head` stay frozen; `save(to:)` writes a release the draft factories read. The target is an `NFKMLXLanguageNet`; a Gemma 4 target has no public builder (`NFKMLXGemmaLanguage` row). |
| `NFKMLXQwen4Exp` | offline | — | public | The smallest release is 180B. Its n-gram table alone is 51 billion parameters. |
| `NFKMLXDeepSeek` | offline | — | internal | Four-bit routed experts and fp8 attention. A gradient needs 510 GB dequantized first. |
| `NFKMLXMamba` | offline | — | public | The smallest release is Codestral-Mamba-7B, which does not fit float32 here. |
| `NFKMLXRoPEScaling`, `NFKMLXChatTemplateRenderer` | untrainable | — | n/a | No parameters. |

## Gemma

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXGemma3` | ships at 270M, 1B, 4B; offline at 12B and 27B | LoRA | public | The `labels=` loss of `Gemma3ForCausalLM` within 1e-5, through `NFKMLXGemma3Language.fineTune`. LoRA on `q_proj` and `v_proj`, PEFT's default for `gemma3_text`. |
| `NFKMLXShieldGemma2` | ships | LoRA | public | The classifier returns no loss; the Gemma 3 model it wraps computes `labels=` with the prompt masked, the answer token's causal loss (`NFKMLXCausalLanguageObjective`, measured by `gemma3_loss`), through `NFKMLXShieldGemma2Backend.fineTune`. LoRA on the decoder's `q_proj` and `v_proj`; the tower and projector freeze. |
| `NFKMLXT5Gemma2` | ships at 270M-270M, 1B-1B, 4B-4B | LoRA | public | The `labels=` loss of `T5Gemma2ForConditionalGeneration`, through `NFKMLXT5Gemma2.fineTune`. LoRA on `q_proj` and `v_proj` in both stacks, `gemma3_text`'s PEFT set, since PEFT names none for `t5gemma2`; the tower and projector freeze. |
| `NFKMLXGemma4VisionNet` | ships | probe | public | Its projections are `NFKGemmaClippableLinear`, which LoRA cannot adapt. The shared `NFKMLXEmbeddingProbe` over the mean of a picture's soft tokens, L2-normalized (`NFKMLXGemma4MultimodalBackend.imageEmbeddings`); a saved probe reloads through `imageProbeBackendWithProbeURL:labels:error:`. |
| `NFKMLXGemma4AudioNet` | ships | probe | public | The same limit and the same probe over a recording's soft tokens (`audioEmbeddings`, `audioProbeBackendWithProbeURL:labels:error:`). Google publishes no training code, so the objective is this package's, on the CLIP-probe precedent. |
| `NFKMLXGemma3n` | offline | — | internal | E2B is 10 GB and E4B is 16 GB, and the per-layer embedding table dominates the working set. |
| `NFKMLXGemmaLanguage` (Gemma 4) | offline | — | internal | The per-layer input embedding alone is 262144 by 8960 on the E-series. MedGemma 2 shares the decoder and the limit. |
| `NFKMLXGemma4UnifiedNet` | offline | — | internal | One released size, the 12B decoder. |
| `NFKMLXGemma4Fusion`, `NFKMLXGemma4ConditionalGeneration` | offline | — | partial | Their only objective runs through the E-series decoder, which is offline at every released size. |
| `NFKMLXGemmaBackend`, `NFKMLXGemma4ImageProcessor`, `NFKMLXGemma4AudioFeatureExtractor` | untrainable | — | n/a | No parameters. |

## Vision language

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXFlorence2` | ships | LoRA | public | Microsoft publishes no script, so the objective is the release's own `labels=` loss. |
| `NFKMLXTrOCR` | ships | full | public | `microsoft/unilm/trocr`'s fairseq recipe, every weight trained, matched within 3e-7. |
| `NFKMLXSmolVLM` | ships | LoRA | public | huggingface/smollm's `vision/finetuning` notebooks: LoRA at rank 8 on every projection of the decoder and on the image tower's queries, keys, and values, or the connector and the decoder whole, under transformers' own loss. The 256M, 500M, and 2.2B share the code. Each layer is recomputed in the backward pass. |
| `NFKMLXQwen3VL` | ships at 2B and 4B; offline at 8B, 32B, 30B-A3B | LoRA | public | QwenLM/Qwen3-VL at 96588727, `qwen-vl-finetune`: LoRA on the decoder's attention projections, or the image merger and the decoder whole, scored on every assistant turn. The adapters save in PEFT's layout and load beside the release. The retrieval heads keep recipes of their own. |
| `NFKMLXPixtral` | offline | — | public | The only release is the 12B Mistral-Nemo decoder, ~24 GB resident for inference alone. |
| `NFKMLXPhi4MM` | offline | — | public | 5.6B, and its own fine-tune scripts train in bfloat16 on large-memory GPUs. |
| `NFKMLXSa2VA` | ships at 1B, 2B, 4B; offline at 7B and above | LoRA | public | bytedance/Sa2VA's own recipe: LoRA rank 128 on the language model plus the mask decoder, objective terms within 2e-7 and the mmengine schedule exact. 1B runs at float32; 4B float32 is ~16 GB of weights before optimizer state. The Qwen-VL and LLaVA overloads round-trip on Sa2VA-Qwen3-VL-2B (untied head, ~22 GB) and the LLaVA-1.5-7B cut. |
| `NFKMLXBagel` | offline | — | public | 14.6B parameters across two weight sets, 29 GB at the released bf16; the reference trains every weight under FSDP, with no adapter option. |

## Embeddings and retrieval

A contrastive model splits the same way every time: a probe or adapter over the frozen embedding is
trainable, and the full fine-tune is offline because the objective needs a large batch of in-batch
negatives.

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXQwen3VLEmbedder` / `NFKMLXQwen3VLReranker` | ships | probe | public | Both objectives at measured parity. The 2B full fine-tune is already named offline. |
| `NFKMLXLaya` | ships | head-retarget | public | `rl_common.proper_reward` at measured parity, with the episode-prefix path. |
| `NFKMLXOpenJevDeBERTa` | ships | head-retarget | public | The release's `decision_loss` with its two AdamW groups. |
| `NFKMLXOpenJev` | ships | LoRA | public | The loader's own loss, saved in the release's PEFT layout. Needs the base at float32: 2B fits on a device; 9B (about 36 GB) and 27B (about 108 GB) do not. |
| `NFKMLXPplxDecider` | ships at Flash, offline at 27B | LoRA | public | The release publishes no training code; the model card names distillation onto the 27B models' full distributions, so the objective is the soft-target cross-entropy, measured against torch's `cross_entropy` on the reference's logits. LoRA on Open-Jev's target set plus the readout, saved as a PEFT adapter that reloads over the release. Flash at float32 is about 18 GB; the 27B at float32 (about 108 GB) does not fit, and a packed layer takes no adapter. |
| `NFKMLXCLIP` | ships | probe | public | The probe ships in `NFKMLXCLIPProbe.swift`. |
| `NFKMLXSigLIP2` | ships | probe | public | The shared `NFKMLXEmbeddingProbe` over the frozen pooled image embedding; a saved probe reloads through `probeBackendWithProbeURL:labels:error:`. |
| `NFKMLXTextEmbedder` | ships | probe | public | `NFKMLXTextEmbeddingBackend`'s identity-initialized adapter under `MultipleNegativesRankingLoss`, the objective measured for Qwen3-VL. |
| `NFKMLXEmbeddingGemma` | ships | probe | public | The same backend adapter over the Dense-projected embedding. The released Dense head stays untouched. |
| `NFKMLXModernBERTReranker` | ships | full | public | sentence-transformers' `BinaryCrossEntropyLoss` with `training_gooaq_bce.py`'s settings, over the whole network or the head alone (`.head`). It also trains under `NFKMLXTrainingEngine` as `gte-reranker-modernbert-base/full`. |
| `NFKMLXTimesFM` | ships | LoRA | public | google-research/timesfm's `finetune_lora.py` under transformers' own loss, at measured parity. |
| `NFKMLXChronos` | ships | full | public | The release's own quantile loss under AutoGluon's trainer settings, over the whole network or the output head alone (`.head`). It also trains under `NFKMLXTrainingEngine` as `chronos-bolt-base/full`. |

## Speech recognition

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXWhisper` | ships | LoRA | public | LoRA on the decoder's attention with the encoder frozen. |
| `NFKMLXGraniteSpeech` | ships | LoRA | public | ibm-granite/granite-speech-models, `fine_tuning_granite_speech.ipynb`: the projector and the release's own audio adapter at 19d8590, or the projector alone at 4afa725, scored on the transcript with the prompt masked. The encoder and the decoder's own weights stay frozen. |
| `NFKMLXVoxtral` | ships | LoRA | public | Mistral publishes no training code for it. The recipe follows Deep-unlearning/Finetune-Voxtral-ASR at fff34515, `train_lora.py`: LoRA at rank 8, alpha 32 on the attention projections of the decoder and the audio encoder, or the decoder alone, under transformers' own `labels=` loss. The adapters save in PEFT's layout and load beside the release. |
| `NFKMLXCanary` | ships | LoRA | public | NeMo's `EncDecMultiTaskModel.training_step` under the release's `model_config.yaml`: its loss, which scores the prompt beside the text, its spectrogram masks, and its dropout. NVIDIA trains every weight and publishes no adapter recipe, so the adapters' rank and rate are this package's choice. The adapters save under NeMo's layer names and load beside the release. |
| `NFKMLXWav2Vec2` | ships | full | public | transformers' `run_speech_recognition_ctc.py`: a retargetable CTC head, the feature encoder frozen, SpecAugment; loss and steps at measured parity. |
| `NFKMLXWav2Vec2Bert` | ships | full | public | Hugging Face's W2V-BERT recipe: the output adapter and a CTC head added, every parameter trained; loss and steps at measured parity. |
| `NFKMLXNemotronASR` | ships | head-retarget | public | The release's `model_config.yaml` loss, NeMo's `RNNTLoss` with FastEmit 0.005 and `mean_volume`, matched against the numba kernel and `RNNTLossPytorch`; the encoder projection, prediction network, and joint retrain over the frozen streaming FastConformer under the release's own optimizer. Transcripts train as text through SentencePiece's encoding, whose ids equal those of the `.nemo`'s SentencePiece model on 29 of 29 transcripts. |
| `NFKMLXParakeet` | ships | head-retarget or full | public | NeMo's token-and-duration transducer loss as the releases' `model_config.yaml` sets it, with its plain transducer draw, spectrogram masks, dropout, optimizer, and schedule. The prediction network and the joint train over a frozen FastConformer by default, and `.everything` trains the encoder too. |
| `NFKMLXVAD` | ships | full | public | The release's own recipe: NeMo's masked cross-entropy, SGD, and `PolynomialHoldDecayAnnealing`, matched by `run_reference.py vad_training`. |
| `NFKMLXSileroVAD` | ships | head-retarget | public | snakers4's `tuning/` (v6.2.1): the decoder alone under Adam at 5e-4, a per-chunk binary cross-entropy weighing non-speech by 0.5. Targets, loss, and two Adam steps measured by `run_reference.py silero_vad_training`. |
| `NFKMLXAudioTagger` | ships | head-retarget | public | PANNs at d2f4b8c: `finetune_template.py`'s new classifier over the frozen Cnn14, `main.py`'s `clip_bce` and Adam with AMSGrad at 1e-3. Loss and three steps measured by `run_reference.py audio_tagger_training`. |

## Translation

Every translator ships the same recipe: LoRA on the decoder's query and value projections with the
encoder frozen, over the reference's teacher-forced `labels=` loss.

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXMarian` | ships | LoRA | public | Measured to 3e-5. |
| `NFKMLXM2M100` | ships | LoRA | public | The round trip runs through `network(directoryURL:)` after the merge. |
| `NFKMLXNLLB` | ships | LoRA | public | The M2M-100 recipe on the same network; target ids lead with the `xxx_Xxxx` code. The round trip runs through `NFKMLXNLLB.network(directoryURL:)` after the merge. |
| `NFKMLXMADLAD` | ships | LoRA | public | On the T5 decoder's projections. The 3B release is 11.8 GB at float32. A streamed load, the 7B at float32 on 32 GB, does not train. |
| `NFKMLXTranslateGemma` | ships | LoRA | public | With the prompt positions masked, the reference's `labels=-100` rule. 12B and 27B stay offline. |
| `NFKMLXSeedX` | ships | LoRA | public | The language family's recipe on the attention `q_proj` / `v_proj`, the prompt masked and the target closed by `</s>`, as the release's reward-model demonstration lays a pair out. A float32 load is 30 GB, so on 32 GB it streams and does not train. |
| `NFKMLXHYMT` | ships | LoRA | public | The language family's recipe on the attention `q_proj` / `v_proj`, the prompt masked and the target closed by the release's first end token, as the release's chat template closes an assistant turn. A 1.8B release trains at float32; a 7B float32 load is 32 GB, so on 32 GB it streams and does not train. Hunyuan-MT and Chimera are 7B and train as the 7B releases do. Hy-MT2-30B-A3B pages its experts on 32 GB, and a paged decoder does not train (the recipe refuses an expert store); its LoRA path is the language family's, on a machine that holds it. |

## Music transcription and structure

| Model | Outcome | Level | Reach | What decides it |
| --- | --- | --- | --- | --- |
| `NFKMLXBasicPitch` | ships | full | public | `models.loss()`, Keras `Adam` at `train.py`'s 1e-3, and the `UnitNorm` kernel constraint over the `.separate` layout's three Keras batch normalizations, matched by `run_reference.py basic_pitch_training`; targets and windows from a recording and its notes, identical to mirdata and `extract_window` by `basic_pitch_targets`. |
| `NFKMLXAllInOne` | ships | full | public | The authors' `compute_losses`, targets, and timm RAdam, each matched by `run_reference.py allin1_training`. A consumer's own annotated tracks replace the Harmonix audio. |
| `NFKMLXHFTTransformer` | ships | full | public | sony/hFT-Transformer at 226992b, `training/` and `corpus/`: eight unweighted terms over both levels, Adam at 1e-4, and dropout 0.1. The recipe makes the trainer's targets and segments from a recording and its MIDI file, matched by `run_reference.py hft_loss`. The released weights are CC BY-NC-SA 4.0, and so is a model tuned from them. |
| `NFKMLXMuScriptor` | untrainable | — | public | The package holds no loss, optimizer, or backward pass, the three-stage pipeline is unreleased, and the weights are CC BY-NC 4.0. |

## Uncertain rows, resolved (2026-09-25)

Each ruling rests on the reference's own files, read at the commit named. The model's entry holds
the recipe detail.

| Model | Outcome | Read |
| --- | --- | --- |
| `NFKMLXDepthAnything` | ships, full | DepthAnything/Depth-Anything-V2 at a561b84, `metric_depth/train.py`. |
| `NFKMLXDepthAnything3` | untrainable | ByteDance-Seed/Depth-Anything-3 at 3d835ec, the whole tree. |
| `NFKMLXU2Net` | ships, full | xuebinqin/U-2-Net at ac7e1c8, `u2net_train.py`. |
| `NFKMLXBiRefNet` | ships, head-retarget or full | ZhengPeng7/BiRefNet at 0dcc783, `config.py`, `loss.py`, and `train.py`. |
| `NFKMLXRVM` | ships, full | PeterL1n/RobustVideoMatting at 53d74c6, `train.py` and `train_loss.py`. |
| `NFKMLXMODNet` | ships, full | ZHKKKe/MODNet at 28165a4, `src/trainer.py`. Its data loader and augmentation are unpublished. |
| `NFKMLXBiSeNetV2` | ships, full | CoinCheung/BiSeNet at 12cd095 and c6d7405, `lib/models/bisenetv2.py` and `tools/train_amp.py`. |
| `NFKMLXPose` | ships, head-retarget | microsoft/human-pose-estimation.pytorch at 49f3f44, `lib/core/loss.py` and the COCO ResNet-50 config. |
| `NFKMLXVitPose` | ships, head-retarget | ViTAE-Transformer/ViTPose at c050ed2, its COCO configs and mmpose losses. |
| `NFKMLXRetinaFace` | ships, full | biubug6/Pytorch_Retinaface at b984b4b, `train.py` and `multibox_loss.py`. |
| `NFKMLXColorizer` | ships, full | richzhang/colorization `caffe` at a1642d6, `train/`; colorization-pytorch at 66a1cb2. |
| `NFKMLXDDColor` | offline | piddnad/DDColor at 2adb63f, `options/train/train_ddcolor.yml`. |
| `NFKMLXRIFEv4` | ships, full | Practical-RIFE's v4.12 and v4.15 training archives (Google Drive, linked at bbfd2ea). |
| `NFKMLXMossFormer2SENet`, `NFKMLXFRCRN` | ships, full | modelscope/ClearerVoice-Studio at 6b3774d, `train/speech_enhancement`. |
| `NFKMLXVoiceRestore` | untrainable | skirdey/voicerestore at bfda753, both branches. |
| `NFKMLXDenoiser` | ships, full | facebookresearch/denoiser at 8afd7c1, `solver.py` and `stft_loss.py`. |
| `NFKMLXDemucs` | ships, full | facebookresearch/demucs `v2` branch at 64ed2cb, `train.py` and `augment.py`. |
| `NFKMLXNAFNet` | ships, full | megvii-research/NAFNet at 2b4af71, basicsr's `ImageRestorationModel`, losses, transforms, and `options/train`. |
| `NFKMLXStyleTransfer` | ships, full | pytorch/examples at acc295dc, `fast_neural_style/neural_style`'s `neural_style.py`, `vgg.py`, and `utils.py`. |
| `NFKMLXAdaIN` | ships, full (decoder) | naoto0804/pytorch-AdaIN at 47950d0, `train.py`, `net.py`, `function.py`, and `sampler.py`. |
| `NFKMLXHTDemucs` | ships, full | facebookresearch/demucs v4.0.1 at ef66d25, `solver.py`, `augment.py`, `train.py`, and `conf/`, with each release's `training_args`. |
| `NFKMLXSNAC` | untrainable | hubertsiuzdak/snac at 8f79a71, the whole tree. |
| `NFKMLXStableAudioDiTNet` / `NFKMLXStableAudioProjectionNet` | ships, LoRA | Stability-AI/stable-audio-tools at 3241adb, `training/diffusion.py`, `training/utils.py`, and `models/lora/`; the release's `model_config.json` for the optimizer. |
| `NFKMLXMarigold`, `NFKMLXSDUpscaler` | ships, LoRA or full | prs-eth/Marigold at 2bfbdea; the upscaler's `ddpm.py` and `x4-upscaling.yaml` in Stability-AI/stablediffusion at cf1d67a. |
| `NFKMLXTAESD` | untrainable | madebyollin/taesd at 401ce45, the whole tree. |
| `NFKMLXLTXVideoVAE` | untrainable | Lightricks/LTX-Video at 4b2d053 and LTX-Video-Trainer at e055182. |
| `NFKMLXLTXTransformer` | ships, LoRA | Lightricks/LTX-Video-Trainer at e055182 (the repository's head on 2026-11-26), `src/ltxv_trainer/` (`trainer.py`, `training_strategies.py`, `timestep_samplers.py`, `ltxv_utils.py`, `config.py`), `scripts/process_videos.py` and `process_captions.py`, and `configs/ltxv_2b_lora.yaml` and `ltxv_2b_lora_low_vram.yaml`; `uv.lock` pins diffusers 0.33.1, peft 0.14.0, torch 2.6.0. |
| `NFKMLXLTX2TransformerNet` | ships, LoRA | Lightricks/LTX-2 at e98f6d9, `packages/ltx-trainer` (`trainer.py`, `timestep_samplers.py`, `training_strategies/`, `configs/t2v_lora.yaml`) and `packages/ltx-core` (`model/transformer/`). |
| `NFKMLXWanTransformerNet` | ships, LoRA | huggingface/finetrainers at 684c0db (`finetrainers/models/wan/`, `utils/diffusion.py`, `trainer/sft_trainer/`); modelscope/DiffSynth-Studio at 1e8ae1d (`diffsynth/diffusion/`, `models/wan_video_dit.py`, `utils/lora/`); kohya-ss/musubi-tuner at f8a1b03 (`training/trainer_base.py`, `networks/lora_wan.py`, `wan/modules/`). |
| `NFKMLXWanAnimate` | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`examples/wanvideo/model_training/lora/Wan2.2-Animate-2-14B.sh`, `diffsynth/models/wan_animate_2_dit.py`, `pipelines/wan_video.py`, `diffusion/loss.py`). |
| `NFKMLXWanFunGenerator` (the Fun transformers) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`examples/wanvideo/model_training/lora/Wan2.2-Fun-A14B-Control.sh`, `-InP.sh`, `-Control-Camera.sh`, `diffsynth/pipelines/wan_video.py` Fun units, `diffusion/loss.py`) for A14B; aigc-apps/VideoX-Fun at 98fffa9 (`scripts/wan2.2_fun/train_control_lora.py` and `.sh`, `videox_fun/utils/discrete_sampler.py`) for 5B. |
| `NFKMLXWanFunGenerator` (the VACE-Fun experts) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`examples/wanvideo/model_training/lora/Wan2.2-VACE-Fun-A14B.sh`, `diffsynth/pipelines/wan_video.py` `WanVideoUnit_VACE` and `WanVideoUnit_InputVideoEmbedder`, `diffsynth/models/wan_video_vace.py`, `diffusion/loss.py`). |
| `NFKMLXWanS2VGenerator` (the S2V transformer) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`examples/wanvideo/model_training/lora/Wan2.2-S2V-14B.sh`, `diffsynth/pipelines/wan_video.py` `WanVideoUnit_S2V` and `model_fn_wans2v`, `diffsynth/models/wan_video_dit_s2v.py`, `diffusion/loss.py`). |
| `NFKMLXWanDancerGenerator` (both transformers) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`examples/wanvideo/model_training/lora/Wan-Dancer-14B-local.sh` and `-global.sh`, `diffsynth/models/wan_video_dit.py` and `wantodance.py`, `diffsynth/pipelines/wan_video.py` `WanVideoUnit_WanToDance_*` and `model_fn_wan_video`, `diffusion/loss.py`). |
| `NFKMLXSkyReelsV2Generator` (the SkyReels transformer) | ships, LoRA | huggingface/finetrainers (`finetrainers/models/wan/base_specification.py` `WanModelSpecification.forward`, `finetrainers/trainer/sft_trainer`, the logit-normal flow-matching draw), over diffusers' `SkyReelsV2Transformer3DModel`. |
| `NFKMLXSelfForcingGenerator` (the causal generator and its critic) | ships, full | guandeh17/Self-Forcing at 33593df (`trainer/distillation.py`, `model/dmd.py`, `model/base.py`, `pipeline/self_forcing_training.py`, `utils/wan_wrapper.py`, `configs/self_forcing_dmd.yaml`). |
| `NFKMLXKreaRealtimeGenerator` (the causal transformer) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`examples/wanvideo/model_training/lora/krea-realtime-video.sh`, `diffsynth/models/wan_video_dit.py`, `diffsynth/utils/state_dict_converters/wan_video_dit.py`, `diffsynth/pipelines/wan_video.py` `model_fn_wan_video`, `diffusion/loss.py`). |
| `NFKMLXSkyReelsV3ReferenceGenerator` (the reference transformer) | ships, LoRA | huggingface/finetrainers (`finetrainers/models/wan/base_specification.py`), the Wan objective `wan_lora_finetrainers` holds; SkyworkAI/SkyReels-V3 publishes no trainer. |
| `NFKMLXSkyReelsV3AvatarGenerator` (the talking-avatar transformer) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`diffsynth/models/wan_video_dit.py`, `diffusion/loss.py`), the Wan objective `wan_lora_diffsynth` holds; SkyworkAI/SkyReels-V3 publishes no trainer. |
| `NFKMLXSkyReelsV3ExtensionGenerator` (the single-shot and shot transformers) | ships, LoRA | modelscope/DiffSynth-Studio at 1e8ae1d (`diffsynth/models/wan_video_dit.py`, `diffsynth/pipelines/wan_video.py` `model_fn_wan_video`, `diffusion/loss.py`), the Wan objective `wan_lora_diffsynth` holds; SkyworkAI/SkyReels-V3 publishes no trainer. |
| The LTX-2 autoencoders and the duration head | untrainable | Lightricks/LTX-2 at e98f6d9, the whole tree; diffusers `pipelines/ltx2/duration_head.py` at fbf49e7. |
| `NFKMLXFlux3TransformerNet` | ships, LoRA | diffusers `examples/dreambooth/train_dreambooth_lora_flux3_klein.py` (sha256 89cc2ff1…, after v0.41.0), its `patchify_latents`, `pack_latents`, `prepare_latent_ids`, `prepare_text_ids`, `compute_density_for_timestep_sampling`, `compute_loss_weighting_for_sd3`, and `Flux3LoraLoaderMixin.save_lora_weights` with `_collate_lora_metadata`. |
| `NFKMLXQwenImageVAE` and the Wan, DC-AE, and FLUX.2 latent autoencoders | untrainable | QwenLM/Qwen-Image at 6b5e1f5; Wan2.1 at 9737cba and Wan2.2 at 1ea34ff; efficientvit at de7d773 and DC-Gen at 5e03d60; black-forest-labs/flux2 at 50fe516. |

Two readings are the weakest. The upscaler's source is a mirror whose commit could not be pinned,
because the original repository is gone. DC-AE's rests on DC-Gen leaving `forward_train`
unimplemented; a later DC-Gen commit that implements it reopens the row.

## Corrections this triage found

Ten entries stated something the code or the reference contradicts. Each was corrected in its class
file on 2026-09-24, and the rows above now agree with the entries.

- `NFKMLXBasicPitch` said the reference publishes no training code. The installed distribution holds
  `train.py` and three loss functions, so the entry now rules it trainable at `full`.
- `NFKMLXSegFormer`, `NFKMLXZeroDCE`, `NFKMLXWhisper`, and `NFKMLXCLIP` each ship a recipe their entry
  never mentioned. Each entry now names its builder, objective, reference optimizer, and round-trip
  test.
- `NFKMLXGraniteSpeech`, `NFKMLXVoxtral`, and `NFKMLXCanary` were ruled out because a labeled
  audio-and-transcript pipeline was beyond the reachable trainer. The shipped Whisper recipe takes
  exactly that input, so each entry now rules its model trainable at LoRA.
- `mlx-models-audio-codecs-music.md` called the BigVGAN and Mimi discriminator constraint
  "untrainable here." Both entries now say `offline`.

Twenty-one of the twenty-four entries in image restoration, video, and text to speech carry no
ruling at all, which is the failure the rule targets.

## Where the work is

Ordered by what a session gets per unit of effort, and grounded in what the triage read.

1. **The small full fine-tunes.** GTCRN, NU-Wave 2, All-In-One, Conv-TasNet, MarbleNet, and Basic
   Pitch ship, and so do the Denoiser, FRCRN, MossFormer2 SE, RetinaFace, the Depth Anything V2
   metric fine-tune, both colorizers, and RIFE v4. Basic Pitch trains the network's `.separate` layout, which keeps the three batch
   normalizations the released ONNX graph folds; its oracle runs the Keras model under
   `basic_pitch_tf`, where `models.model()` at its defaults builds exactly the released SavedModel's
   variables. Every model the 2026-09-25 triage added to this bucket ships.
2. **The head retargets whose loss is already published and portable.** YOLO ships, every
   generation, and RT-DETR ships, every release of both versions. Silero VAD, the PANNs tagger,
   DeepLabV3, and BiSeNet V1 and V2 ship. RF-DETR and its segmentation head and the other segmenters
   remain.
3. **Reachability for the language decoders.** The dense Qwen, Qwen3.5 hybrid, and Gemma 3 decoders
   ship LoRA recipes at 4B and under. `NFKMLXGemma2Net` and the speech and vision-language decoders
   that are trainable at LoRA remain.
4. **Parakeet's duration term.** `NFKMLXNemotronASRObjective` ships the transducer's forward recursion.
   The token-and-duration loss adds the duration logits to it. NeMo's `TDTLossPytorch` is pure PyTorch
   and portable.
