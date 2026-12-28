<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: image restoration and enhancement

Upscaling, denoising, inpainting, stylization, low-light, colorization, face restoration.

- `NFKMLXRealESRGAN` (`@objc`) — a real single-forward upscaler: the Real-ESRGAN generator (RRDBNet)
  in `MLXNN` (`Conv2d` + `leakyRelu`, norm-free), run through `NFKMLXModuleBackend` for ×4 upscaling.
  `+register` puts it in the registry under `real-esrgan-x4`, so ObjC/MetalForge builds it by name (and
  downloads weights via `NFKMLXHub`). The module structure and parameter names mirror the reference
  PyTorch `RRDBNet`, so `loadWeights(into:from:)` loads a safetensors checkpoint (`loadArrays` →
  `update(parameters:)`), transposing 4-D conv weights from PyTorch `[out,in,kH,kW]` to MLX
  `[out,kH,kW,in]`. A `.pth` release converts to safetensors first with
  `Tools/realesrgan-to-safetensors/convert.py`; the weight-load path is proven offline by a test that
  saves the net's params in PyTorch layout, reloads through the transpose, and confirms the forward
  matches. Adds the `MLXNN` product of `mlx-swift` to the target. Reference parity against the general
  ×4 release (cosine 0.9999947) and the anime release, a six-block generator where the general one has
  twenty-three (0.9999956). A release that unshuffles its input (×2 by 2, ×1 by 4) reflect-pads the bottom
  and right to a multiple of the unshuffle and crops the output to `side · scale`, as `RealESRGANer`'s
  `mod_pad` does, so an odd side runs. The backend carries an input's alpha through the network's own
  resize of it (`carriesAlpha`), and so do the other restorers, the colorizers, and AdaIN. The two later releases run a different generator: `SRVGGNetCompact`
  (`NFKRealESRGANCompactNet`, `NFKMLXRealESRGANVariant.generalX4V3` / `.animeVideoV3`) is a flat body of
  3×3 convolutions each followed by a per-channel PReLU, then one pixel shuffle plus a nearest-neighbor
  residual, with no RRDB blocks at all. The reference holds the whole stack in one `nn.ModuleList`, so
  the port holds a `[Module]` array and the activations keep their own indices. The two releases differ
  only in body length, 32 convolutions for `realesr-general-x4v3` and 16 for `realesr-animevideov3`.
  Both at reference parity (0.9999999999997835 and 0.9999999999998643).
- `NFKMLXNAFNet` (`@objc`) — a real single-forward restoration network (denoise / deblur): a U-shaped
  stack of NAFBlocks (SimpleGate + Simplified Channel Attention, channel LayerNorm = last-axis in NHWC,
  PixelShuffle up) in `MLXNN`, run through `NFKMLXModuleBackend` (image → restored image at input size,
  padding to `2^levels` and cropping back). `+register` under `nafnet`; `NFKMLXNAFNetConfiguration` sets
  width and block counts (default SIDD width 32). Block names (`conv1`…`conv5`, `norm1/2`, `beta`,
  `gamma`) match the reference; `Tools/nafnet-to-safetensors/convert.py` renames `middle_blks`/`ups.N.0`/
  `sca.1` so a real checkpoint loads directly. Reference parity against megvii-research's own NAFNet on
  the released SIDD width-32 denoiser (cosine 0.9999972, mean |difference| 0.00098 through the backend's
  8-bit bridge), every parameter covered on the first triage run. The weights are not Drive-only:
  `huggingface.co/nyanko7/nafnet-models` mirrors all five releases. The GoPro deblurrer is also at
  parity (0.9999973), a block-layout change rather than a width one: it puts twenty-eight of its blocks
  in the last encoder stage and one in the middle, where SIDD spreads `[2, 2, 4, 8]` with twelve, so a
  checkpoint fits only the geometry it was trained as. The REDS release is that same distribution at
  twice the width (0.9999971), which separates a wrong width from a wrong block layout. The two width-64
  releases are also at parity: `siddWidth64` (SIDD's distribution at width 64, 0.99999986) and
  `goProWidth64` (the REDS geometry trained on GoPro, 0.9999999966). The GoPro width-64 record must be
  made from the photographic plate: on the synthetic plate the reference itself diverges (output range
  −111 to 110), so a record made from it reproduces exactly while measuring nothing (the first run read
  0.527 against that record). `NFKMLXNAFNetVariant` (`.sidd`/`.goPro`/`.reds`/`.siddWidth64`/`.goProWidth64`)
  selects the geometry from Objective-C.
  The channel layer norms use basicsr's epsilon of 1e-6, and the forward zero-pads to a multiple of 16 and
  crops back, as the reference's `check_image_size` does. The GoPro, REDS, and GoPro width-64 test
  configurations run `NAFNetLocal`, and so does the backend for those releases (`localPoolingBase` 384):
  each channel attention averages over a window of 384 pixels at the first level, halved per level, the
  map's edge replicated (an integral image, `NFKNAFBlock.pooled`), and pools globally where the window
  covers the map. SIDD runs `NAFNet`'s global pool. The parity records feed 256² plates, where the window
  covers the map, so they are unchanged. Each release's backend reports its own registry name.
  **Customization ships** at `full` (`NFKMLXNAFNetTraining.swift`), measured against megvii-research/NAFNet's
  basicsr at 2b4af71 (`run_reference.py nafnet_training`) on the released SIDD width-32 denoiser.
  - `NFKMLXNAFNet.fineTune` trains every parameter on degraded and clean pairs `[N, H, W, 3]`, with
    `NFKMLXNAFNetObjective`, basicsr's `PSNRLoss`: `10 / ln 10` times the batch mean of `log(mse + 1e-8)`.
  - `NFKMLXNAFNetTrainingRecipe` holds each release's option file: AdamW at 1e-3 with betas 0.9 and 0.9, decay
    0 for SIDD and 1e-3 for GoPro and REDS on every parameter, the gradient clipped at 0.01 (`use_grad_clip`,
    on by default), and `CosineAnnealingLR` to 1e-7 over 200,000 or 400,000 updates.
  - `NFKMLXNAFNetAugmentation` is the paired dataset's 256-pixel crop at the same place in both images, with
    the horizontal flip, vertical flip, and transpose for GoPro and REDS, each example drawing its own. A pair
    smaller than the crop is mirrored with its edge repeated, OpenCV's `BORDER_REFLECT`.
  - Measured on two 64-pixel noisy photographs, each figure against float64: the restoration within 7.10e-8
    (reference float32 6.99e-8), the loss -30.712341 vs -30.712343, and the global gradient norm 92.02206 vs
    92.022095.
  - Ten gradients through the depthwise convolutions, the channel attention, the norms, `beta` and `gamma`, the
    upsampler, and the ending land within 1.83e-6 of float64, each within 1.32 times the reference float32's
    own distance. The loss after one step is -34.412937 vs -34.41294.
  - The crop and flips, replayed from the reference's draws, are exact.
  - The GoPro and REDS releases train through `NAFNetLocal`. Its channel attention pools over a window 1.5
    times the 256-pixel training crop, which covers the crop, so training pools globally as `NAFNet` does.
- `NFKMLXLaMa` (`@objc`) — a real single-forward inpainter: the LaMa FFC-ResNet generator in `MLXNN`
  (each Fast Fourier Convolution runs a spatial branch and an FFT spectral branch via `MLXFFT`
  `rfft2`/`irfft2`, orthogonally normalized), run through an `NFKMLXMattingBackend` (plate under
  `NFKInputImage`, mask under `NFKInputMask`). `+register` under `lama-inpaint`. The publisher ships the
  Lightning checkpoint inside `smartywu/big-lama`'s `big-lama.zip`, which the hub does not unpack; the
  catalog downloads `camenduru/big-lama`'s `big-lama/models/best.ckpt` at `3576f52d`, the same file byte for
  byte (SHA-256 `fccb7adf…d5d423`, 410,046,389 bytes), and the native torch reader loads it as published,
  stripping the `generator.` prefix itself. The configuration
  defaults are big-lama's own `config.yaml`: 64 base channels, three downsampling stages, 18 residual
  blocks, ratio 0.75 through the trunk and at the last downsample only, sigmoid output.
  `remapReferenceKey` translates the checkpoint's flat `model.N` Sequential (the parameter-free entries
  — reflection pads, the tuple concatenation, the activations — still consume an index, so the
  upsampling triples start at 24), plus the spectral branch's `conv1.0`/`conv1.1` narrowing. The
  upsampling transposed convolutions carry `outputPadding` 1 (without it they land a pixel short of
  doubling, which an output resize can only paper over) and load with `transposed(1, 2, 3, 0)`, not the
  forward convolutions' axis order. Reference parity against advimman's own FFCResNetGenerator on the
  released big-lama (inpainted cosine 0.9999999999997, mean |difference| 5.9e-8). The convolutions
  reflection-pad, as the reference's `padding_mode='reflect'` does; edge padding instead scores 0.99857
  / mean 0.00503, so the approximation this model shipped with was a real defect, measured both ways.
  The backend binarizes the mask (`> 0`), pads the plate and the mask to a multiple of 8 by mirroring with
  the edge repeated (`pad_img_to_modulo`'s symmetric `np.pad`), and crops the result
  (`inpaintAnySize`).
- `NFKMLXStyleTransfer` (`@objc`) — a real single-forward stylizer: Johnson et al.'s `TransformerNet`
  (three downsampling convs → five residual blocks → two nearest-upsample convs → output conv, each
  instance-normalized) in `MLXNN`, run through `NFKMLXModuleBackend` (image → stylized image at input
  size). `+register` under `fast-style-transfer`; the style is baked into the weights (one checkpoint =
  one style). Reference parity against pytorch/examples (cosine 0.9999926). Reaching it required real
  reflection padding (`NFKMLXResample.reflectPadded`, a mirror gather — MLX pads with a constant or the
  edge value only): with edge padding the mean pixel error was 0.049, and only a quarter of that sat at
  the border, because the instance norms are global and carry a border approximation into every pixel.
  Names match the reference, so `Tools/style-transfer-to-safetensors/convert.py` only drops the
  deprecated InstanceNorm running-stats keys.
  **Customization ships** at `full` (`NFKMLXStyleTransferTraining.swift`), measured against the PyTorch
  examples' `fast_neural_style/neural_style` at acc295dc (`run_reference.py style_transfer_training`) on
  torchvision's VGG-16 weights.
  - `NFKMLXStyleTransfer.network(weightsURL:)` builds the public `NFKMLXStyleTransferNet`. Nil weights train
    from scratch, as the reference does for every style; a fresh network draws its convolution biases
    uniform within `±1/√fan_in`, as `torch.nn.Conv2d` does, where MLX starts them at zero.
  - `NFKMLXStyleTransfer.fineTune` trains every parameter with `NFKMLXStyleTransferObjective`: a content term
    over VGG-16's relu2_2 at 1e5 and a style term over the Gram matrices of relu1_2, relu2_2, relu3_3, and
    relu4_3 at 1e10, each a mean squared error, a Gram matrix divided by its channels times its positions.
    Images arrive in `0...1` and scale to `0...255` as `ToTensor().mul(255)` does; each side is divided by
    255 and standardized by ImageNet's statistics. The optimizer is Adam at 1e-3 with no schedule.
  - The reference resizes COCO 2014 to 256 on the shorter side and center-crops it to 256 × 256, four to a
    batch, for two epochs; the resize and crop are the caller's.
  - A bias whose constant reaches an instance norm through linear layers alone has a gradient of zero up to
    rounding, in the reference as here: every convolution's but the last, and each residual block's second
    norm's. The record leaves them out.
  - A fresh network's float32 gradient is a coin flip at its kinks. Its output is nearly flat, so VGG's
    max-pools sit on near-ties (the closest gap 1.49e-8 of its layer's scale), and three in5 ReLU inputs sit
    3.43e-7 from zero, inside float32's rounding. torch's NCHW forward lands every one of them on float64's
    side (the ten gradients upstream of in5 1.7e-4 to 2.7e-4 from float64); torch's channels-last forward
    and MLX's flip two, and the instance norms amplify each flip, to 3.5e-3 to 6.1e-3. A forward four times as accurate as torch's
    still flips. The record therefore holds two states.
  - Both states run in float64 on MLX's CPU, which has no float64 convolution, so a float64 input takes one
    matrix product per kernel tap. Each matches the reference's float64 within 5.4e-12: the stylized output,
    both terms, thirteen gradients, and the global norm.
  - The `trained` state is the network after 300 of the reference's updates, on a 32-pixel image drawn
    until its float64 forward keeps every transformer ReLU input 2e-5 from zero and every VGG ReLU input and
    max-pool gap 5e-6 of its layer's scale from a tie (2.76e-5, 1.27e-5, and 4.06e-5 measured). There the
    float32 step lands the stylized output within 1.03e-6 of float64 (reference float32 1.98e-6), and the
    thirteen gradients within 2.54e-6, each within 0.51 times the reference float32's own distance. The
    terms are 9483167.0 and 5.3206502e8 against float64's 9483167.0 and 5.320652e8, the global gradient
    norm 1.3877896e10 against 1.3877896e10, and the loss after one step 2.9374547e8 against 2.9374586e8.
- `NFKMLXAdaIN` (`@objc`) — arbitrary style transfer (naoto0804's `pytorch-AdaIN`), the successor to
  the one-style-per-checkpoint `NFKMLXStyleTransfer`. A normalized VGG-19 truncated after relu4_1
  encodes both images, adaptive instance normalization moves the content features onto the style's
  per-channel mean and standard deviation, and a mirrored decoder inverts the result. Both networks are
  flat `nn.Sequential` stacks in the reference, so each is a `[Module]` array whose indices are the
  reference's own and whose parameter-free slots (reflection padding, ReLU, pooling, upsampling) hold
  their index with marker modules; the released VGG carries all 19 layers and the loader keeps the
  truncated prefix. The encoder and the decoder ship as separate files, so the factory takes both URLs,
  and a decoder trained through a wrapper module carries a `net.` prefix the loader strips. Run through
  `NFKMLXModuleBackend`: the content image is `NFKInputImage`, the style image is `NFKInputControl`, and
  the core's `NFKParameterStrength` blends the normalized features against the content's own. A request
  with no style returns the reconstruction, and a style that is no image is refused. Both images
  are resized as `test.py`'s `transforms.Resize(512)` resizes them (the shorter side to 512, Pillow's
  bilinear filter), so the output's shorter side is 512. The registry hands over the decoder's URL alone;
  `encoderURL(forDecoderAt:)` finds `vgg_normalised.pth` beside it, then in the cache that holds the
  decoder's URL download, then in the default cache, and throws when none holds it, since a random
  encoder stylizes nothing. The catalog's source is the decoder's URL with the encoder as a second file
  carrying its own URL, so a catalog download fetches both. The plate
  reaches the encoder unnormalized because the released VGG's first 1×1 convolution carries the
  normalization. The seam that decides parity is the variance: the reference reads `Tensor.var`, whose
  default correction is 1, so a population variance shifts every feature by `sqrt(n / (n − 1))`.
  Reference parity throughout (content features 0.9999999999987861, style features 0.9999999999989787,
  normalized 0.9999999999989898, decoded image 0.9999999999997728).
  **Customization ships** at `full` over the decoder (`NFKMLXAdaINTraining.swift`), measured against
  naoto0804/pytorch-AdaIN at 47950d0 (`run_reference.py adain_training`) on the released VGG and decoder.
  - `NFKMLXAdaIN.network(encoderURL:decoderURL:)` builds the public `NFKMLXAdaINNet`, `NFKMLXAdaINEncoder`,
    and `NFKMLXAdaINDecoder`. A nil decoder trains from scratch with `torch.nn.Conv2d`'s bias draw. The
    decoder loader also reads a decoder saved from this module, whose keys carry the `layers` array's name.
  - `NFKMLXAdaIN.fineTune` trains the decoder with the encoder frozen, as `train.py` does. The encoder is
    also the loss network: `intermediates(_:)` returns relu1_1, relu2_1, relu3_1, and relu4_1, the reference
    `Net`'s `enc_1` to `enc_4` slices.
  - `NFKMLXAdaINObjective` is `net.Net.forward`: a content term between the decoded image's relu4_1
    features and the normalized features it was decoded from, and a style term summing, over the four
    activations, the mean squared error between the per-channel means and between the deviations, each the
    square root of the unbiased variance plus 1e-5. The factors are 1 and 10.
  - The optimizer is Adam at 1e-4 over the decoder, divided by `1 + 5e-5 · i` before update `i`
    (`adjust_learning_rate`, `NFKMLXLearningRateSchedule.inverseTime`). `NFKMLXAdaINAugmentation` is the
    training transform's `RandomCrop(256)`, each image drawing its own top and left; the `Resize((512, 512))`
    before it is the caller's.
  - Measured on two 64-pixel content images and two style images, each figure against float64: the decoded
    image within 5.03e-6 (reference float32 5.17e-6), the content term 29.964052 vs 29.964008, the style
    term 231.6912 vs 231.6911, and the global gradient norm 54379.06 vs 54378.863.
  - The weight and bias gradients of all nine decoder convolutions land within 1.69e-3 of float64, each
    within 1.004 times the reference float32's own distance. The loss after one step is 1638.9376 vs
    1639.0297, the reference float32 1638.939. The crops, replayed from torchvision's draws, are exact.
- `NFKMLXCodeFormer` (`@objc`) — real face restoration: the reference CodeFormer (sczhou) in `MLXNN` —
  a VQGAN encoder and generator built as the reference's flat heterogeneous `blocks` list (residual
  blocks with a 1×1 skip projection where the width changes, single-head spatial attention at
  resolution 16, asymmetric-pad stride-2 downsamples, nearest ×2 upsamples; GroupNorm at epsilon
  1e-6), a codebook under `quantize.embedding`, and a Transformer code-predictor whose queries and
  keys carry the position embedding while the values do not (the reference's fused
  `in_proj_weight`/`out_proj` layout is kept). The quantized features **always** take the degraded
  latent's per-channel statistics (`adaptive_instance_normalization`): the reference's signature
  defaults `adain=False`, but its released `inference_codeformer.py` passes `True`, and matching the
  shipping behavior rather than the signature default is a ratified decision. The
  **controllable feature transformation** (`NFKCFFuseBlock`, one per connect resolution 32/64/128/256)
  modulates the generator with a learned scale and shift weighted by the fidelity `w` — 0 is full
  generative quality, 1 keeps the degraded input's detail. Run through `NFKMLXModuleBackend` (aligned
  face → restored face at the model resolution). `photoBackendWithFidelity:weightsURL:` takes a whole
  Photograph: it detects every face, skips one whose eye distance is under 5 pixels (the reference's
  `eye_dist_threshold`), aligns each to the reference's five-point 512 template on the reference's gray
  border (BGR 135, 133, 132), restores it, and composites the result back through the inverse transform
  with a feathered edge. Detection and
  alignment are `NFKMLXFaceAlignment`, built on **Vision** — no weights, no download, no third-party
  code, which is the rule the core applies to its own backends. It is not facexlib's RetinaFace, so a
  crop here is not byte-identical to the reference pipeline's and a restored photograph differs slightly
  from it; what the model does to a crop is unchanged, and that is what the parity record measures. The
  alignment is a **similarity** transform (uniform scale, rotation, translation, no shear), solved in
  closed form as one complex multiply over the centered point sets — a full affine would stretch the
  face onto the template exactly and hand the model a distorted subject. Vision reports each feature as
  a contour rather than a point, so an eye is its centroid, the nose is the lowest point of its contour,
  and the mouth corners are the outer lip's extremes in x. An image with no detectable face passes
  through unchanged. The detector is selectable and defaults to RetinaFace, the reference
  pipeline's own, which reads the photograph with its shorter side at 640 (`INTER_AREA` down,
  `INTER_LINEAR` up, `NFKMLXScaledFaceDetector`) as `get_face_landmarks_5(resize=640)` does;
  `photoBackendWithFidelity:weightsURL:detectorWeightsURL:` takes its 1.7 MB checkpoint. The crop stays
  close to facexlib's without matching it: the similarity is a least-squares fit where facexlib runs
  LMEDS, the warp is CoreGraphics', and the reference's enlargement of a photograph under 512 and its
  face-parsing paste mask are not run. `NFKMLXVisionFaceDetector` is the alternative when
  a download-free path matters more than matching the reference. They disagree measurably — on the validation portrait, box IoU
  0.65 and a worst landmark disagreement of 15.7 px over a 960×1200 frame — so the choice changes the
  restoration, and `NFKMLXFaceAlignmentTests` records that number rather than describing it.
  A landmark assertion cannot validate the crop — the transform maps landmarks
  onto the template by construction, so it stays true however the drawing lands. Only the crop's
  Content can: `testTheAlignedCropContainsTheFace` detects a face inside the crop and checks it fills
  and centers it. That is what caught a real defect here — CoreGraphics orients an image for a y-up
  space, so drawing inside the flipped context produced a crop mirrored about the image's centre (the
  subject's chest instead of the face) while every number stayed in tolerance. Both the crop and the
  paste-back therefore carry a second, per-draw flip. `IK_VAL_FACE` is the portrait the detection tests
  read: a NASA Apollo XI photograph, a US government work and public domain, fetched by
  `Tools/validation-assets/fetch.py` as an `input` asset (no conversion step). `+register` under
  `codeformer`. `w` is the Objective-C knob (`+backendWithFidelity:weightsURL:error:` and its two
  download peers, clamped to 0…1) — the same role the variant enums play for the models that have
  them, since one backend restores at one fidelity. `remapReferenceKey` translates the fuse dictionary's resolution keys and the
  positional Sequentials (`scale.0`, `idx_pred_layer.0/1`) — the coders' `blocks.N` indices land on
  real arrays and pass through. Reference parity against CodeFormer's own architecture on the
  released `codeformer.pth` at the real inference settings (w 0.5, AdaIN on): code logits cosine
  0.9999999999985, **code agreement 1.0**, restored face 0.9999999999987, and the public backend path
  0.9999968 (8-bit CGImage quantization). Forward, fidelity effect, geometry, remap, and round-trip
  tested.
- `NFKMLXZeroDCE` (`@objc`) — a real single-forward low-light enhancer: the Zero-DCE DCE-Net (seven
  3×3 convs with U-style skip concatenations → 24 curve-parameter channels) in `MLXNN`, run through
  `NFKMLXModuleBackend` (dark image → brightened image). Enhancement applies `x = x + r·(x²−x)` eight
  times. `+register` under `zero-dce`. Names match the reference (`e_conv1`…`e_conv7`), so
  `Tools/zero-dce-to-safetensors` only extracts. Forward + round-trip tested.
  **Customization is zero-reference and it ships** (`NFKMLXZeroDCETraining.swift`): `fineTune` trains
  on unlabeled photos against `NFKMLXZeroDCEObjective`, the reference's four `Myloss.py` losses at its
  weights (exposure 10, color 5, smoothness 200, spatial 1), with `wellExposedLevel` as the consumer's
  brightness preference. All four match the reference to float precision
  (`run_reference.py zero_dce_losses`, `testZeroDCETrainingLossesMatchTheReference`). The reference
  optimizer is torch's Adam at 1e-4 with its L2 weight decay 1e-4 (`NFKMLXReferenceOptimizers.l2Adam`).
  `testAFineTunedCheckpointLoadsThroughThePublicFactory` reloads the result through `backend(weightsURL:)`.
- `NFKMLXZeroDCEPlus` (`@objc`) — Zero-DCE++, the authors' own successor, registered as `zero-dce-plus`.
  The seven convolutions become depthwise-separable pairs (`CSDN_Tem`: a grouped 3×3 followed by a 1×1),
  the 24 curve channels collapse to ONE shared three-channel curve reused across all eight iterations,
  and the estimator runs at a reduced resolution (`scaleFactor` 12) with the curve map lifted back by an
  align-corners bilinear upsample. The backend refuses an image with a side under `scaleFactor`, whose
  reduced map would hold no pixel. Reference parity against the authors' `Zero-DCE++` on their released
  weights (curve map 0.9999999999998159, enhanced image 0.9999999999999741).
  **Customization is zero-reference and it ships** (`NFKMLXZeroDCEPlusTraining.swift`): `fineTune` trains
  on unlabeled photos against `NFKMLXZeroDCEPlusObjective`, Zero-DCE's four losses weighted as
  Li-Chongyi/Zero-DCE_extension 09f202b `Zero-DCE++/lowlight_train.py` weights them (smoothness 1600 over
  the shared three-channel curve map, spatial 1, color 5, exposure 10 toward 0.6). The script trains the
  estimator at scale factor 1, and the release runs at 12. `NFKMLXZeroDCEPlusObjective.scaleFactor` sets
  the training factor, and the network keeps its own for inference (`enhancedWithCurve(_:scaleFactor:)`).
  The optimizer is torch's Adam at 1e-4 with its L2 decay 1e-4 and a clip at 0.1. Training parity on the
  released weights at both factors (`run_reference.py zero_dce_plus_training`,
  `testZeroDCEPlusTrainingMatchesTheReference`): the enhanced image and the curve map within 1.4e-7 of
  float64 (reference float32 1.5e-7 and 1.6e-7); the four terms and the global gradient norm (10.32555 vs
  float64 10.325522) within float32 rounding; every gradient within twice the reference's float32
  distance from float64 (1.7e-7 to 9.2e-6, the reference's 2.0e-7 to 9.0e-6); the total after one step
  0.32763225 vs float64 0.32763222. `testAFineTunedCheckpointReloadsThroughThePublicFactories` reloads the
  result through `network(weightsURL:)` and `backend(weightsURL:)`.
- `NFKMLXSwinIR` (`@objc`) — real transformer super-resolution: SwinIR (shallow-feature conv → residual
  Swin Transformer blocks → pixel-shuffle upsampler) in `MLXNN`, with real window attention — window
  partition/reverse, cyclic shift with the standard attention mask, and a relative-position bias table
  gathered by a precomputed index. Run through `NFKMLXModuleBackend`; `upscaleAnySize` pads the bottom
  and right by mirroring to `(side / window + 1) · window`, as `main_test_swinir.py` does, and crops the
  output to `side · scale`. Each variant's backend reports its own registry name. `+register` under
  `swinir-x4`. Reference parity against JingyunLiang's own
  `network_swinir.py` on the released `001_classicalSR_DIV2K_s48w8_SwinIR-M_x4` (cosine 0.99986, mean
  pixel |difference| 0.0037). The input is **RGB-mean centered** — the reference subtracts
  `(0.4488, 0.4371, 0.4040)`, scales by `img_range`, and restores it at the end; leaving that out was
  the fifth missing input normalization in this sweep.
  Non-power-of-two scaling is implemented and at parity on the released x3 (cosine 0.99987, mean
  0.0036). The reference `Upsample` reaches a power-of-two scale with repeated ×2 pixel-shuffle stages
  and a scale of three with one ×3 stage, because a factor-3 shuffle is not a composition of factor-2
  ones — so an x3 checkpoint packs `9·C` channels into a single stage where x4 packs `4·C` into each of
  two, and fits only its own geometry. `NFKMLXSwinIRVariant` selects the release, and `NFKMLXSwinIR.makeNet` throws
  `unsupportedConfiguration` for a scale the reference builds no upsampler for, rather than silently
  truncating `log2`. x8 is the same network with a third ×2 stage (0.99990). The lightweight
  release is not the classical network at a smaller size: it reconstructs through the reference's
  `pixelshuffledirect` — one convolution to `3·scale²` channels and a single shuffle, with neither the
  convolution before the upsampler nor the one after it — so `convBeforeUpsample` and `convLast` are
  absent rather than unused, and its checkpoint carries a single `upsample.0` (0.99991, mean 0.00097). The shuffle itself is
  the shared `NFKMLXPixelShuffle`, which BiSeNet, RIFE, VideoSR, and SwinIR all use. Forward, window
  helpers, and round-trip tested.
  Every released SwinIR now loads (`NFKMLXSwinIRVariant`: `.classicalX2`, `.lightweightSRX3`,
  `.lightweightSRX4`, `.realWorldX4Medium`, `.realWorldX4Large` beside the four above), each at float
  parity ≥ 0.9999999999993 with a mean pixel difference under 4e-7. The two real-world GAN releases
  reconstruct through the reference's **`nearest+conv`** upsampler (`NFKMLXSwinIRUpsampler.nearestConv`:
  a 64-wide tail, two nearest-×2 + convolution + leaky 0.2 stages, `conv_hr`, `conv_last`) instead of the
  pixel shuffle, and the large one is 240 wide over nine six-block groups with the **`3conv` residual
  connection** (`NFKMLXSwinIRResidualConnection.threeConv`: a 3×3 → 1×1 → 3×3 squeeze at a quarter width
  with leaky 0.2 between, after every RSTB and after the body; the remap moves `conv_after_body.N` and
  `layers.K.conv.N` onto `conv_after_body_3conv` / `layers.K.conv3`). Reaching them found a real
  defect in the classical tail: `conv_before_upsample` activates with a leaky ReLU at 0.01, not the
  plain ReLU this port had shipped with — on the released classical ×4 through the backend's 8-bit
  bridge the mean pixel difference fell from 0.0037 to 0.00136 (×3 0.0036 → 0.00119, ×8 0.0035 →
  0.00095); the lightweight release has no such tail and is unchanged.
  Default request (2026-12-05): the tail runs over row strips with its halo, and each strip evaluates
  before the next (`upscale(_:evaluatingStrips:)`; a training forward passes `false`). Unevaluated strips
  hold every strip's Winograd transforms until the command buffer completes. A 1024² input peaks above
  the weights at 8.66 GB for classical ×2, ×3, ×4 and real-world M, 9.51 GB for classical ×8, 10.55 GB
  for real-world L, 4.10 GB for the lightweight releases, and 4.30 GB for `swinir-x4`.
  Training, for SwinIR and HAT both: `NFKMLXSuperResolutionTraining.swift` follows cszn/KAIR at fc1732f
  (`models/model_plain.py`, `options/swinir`) and XPixelGroup/HAT at 1638a9a (`options/train`). The loss is the mean
  absolute error of the unclamped output. Adam runs at KAIR's halved rate (1e-4, betas 0.9/0.999) and at HAT's fine-tune
  rate (1e-5, betas 0.9/0.99), and halves at the options' own fractions of the run. Each block draws one factor for its
  attention branch and one for its MLP branch at a rate rising to 0.1; HAT's convolution branch and its overlap block drop
  nothing. A block recomputes its activations in the backward pass, and its factors enter as inputs, so the rerun reads
  the same draws. A batch runs one picture at a time, because the window helpers hold one. The real-world releases'
  adversarial stage is not ported, so the recipe gives them their first stage's objective alone. A file
  `NFKMLXWeights.save` wrote skips the key remap: the reference's stage 2 and the module's stage 2 are different
  convolutions at ×8.
  One training step on each release, against the reference in float64 (`run_reference.py super_resolution_loss`):

  | Release | Loss, ours and the reference's | Enlarged picture | Lowest gradient cosine |
  | --- | --- | --- | --- |
  | SwinIR classical ×2 | 0.4236579, 0.4236579 | 0.9999999999995002 | 0.9999999999882172 |
  | HAT-L ×4 | 0.45251292, 0.45251292 | 0.9999999999972042 | 0.9999126223989342 |

  Two sets of HAT-L's gradients are held another way, and the test names every one of them.
  - Nine are exactly zero in the reference, and ours must be exactly zero. In three blocks the channel attention squeezes
    these pictures to negative values alone, so its ReLU passes nothing on.
  - Sixteen, all in the channel attention of four more blocks, have norms under 1e-10 of the largest gradient. The
    reference's own float32 step misses its float64 step there by the same amount as ours, to within 6.4e-8 of the
    cosine. They are held to the reference's float32 gradient, at a cosine of 0.9999999999997 or better. The test's norm
    check says nothing about them, because its floor of 1e-8 is far above their size.

- `NFKMLXHAT` (`@objc`) — HAT, the Hybrid Attention Transformer (XPixelGroup), SwinIR's successor for
  super-resolution. The window self-attention, the window partitioning and the shifted-window mask are
  SwinIR's, so `NFKSwinOps` and `NFKSwinWindowAttention` carry over unchanged. HAT adds two things. Every
  block gains a channel-attention convolution branch (`CAB`: a 3×3 to a narrow waist, GELU, a 3×3 back,
  then RCAN channel attention) summed into the residual at `conv_scale` 0.01. Every group ends with an
  overlapping cross-attention block whose queries come from a 16-wide window and whose keys and values
  come from a 24-wide window centered on it, which the reference builds with `nn.Unfold` and the port
  builds with a two-axis gather over a zero-padded map. `NFKMLXHATVariant` selects the geometry
  (`.base` and `.realWorld` are 6 groups of 6 blocks at 180 channels, `.large` is 12 groups), and the
  released checkpoints carry their tensors under `params_ema`, which the native reader already unwraps.
  The backend reflect-pads the bottom and right to a multiple of the 16-wide window and crops the output
  (`upscaleAnySize`), as the reference's `pre_process` and `post_process` do.
  The trap is the overlapping relative-position index: the reference's own arithmetic leaves NEGATIVE
  entries in that table and PyTorch reads a negative index from the end of the tensor. The raw values
  span exactly the table size, so the port takes the index modulo `(window + overlap window − 1)²` and
  the parity test compares both index tables against the checkpoint's own buffers. Reference parity on
  HAT-L ×4 and Real-HAT-GAN ×4 through every seam (HAT-L: shallow 0.9999999999998852, first block
  0.9999999999998327, first overlapping attention 0.9999999999983605, first group 0.9999999999995531,
  deep features 0.9999999999993273, upscaled image 0.9999999999997842; Real-HAT-GAN: 0.999999999999886,
  0.9999999999998452, 0.9999999999988557, 0.9999999999995886, 0.9999999967383821, 0.9999999999978274).
  HAT-S has no released checkpoint outside Google Drive, so it ships no preset.
  Default request (2026-12-05): the overlapping cross-attention block runs over pieces of window rows. A
  piece projects its own rows and the four rows past each side its keys and values read, pads with zeros
  only at the map's edges, and attends, projects, and runs the MLP for its own tokens. Every step is per
  token or per window, so the pieces equal the whole block bit for bit
  (`testHATsOverlapBlockSplitIntoWindowRowPiecesEqualsTheWholeBlock`). Over a whole 1024² map the block's
  projection, unfolded keys and values, and scores rose 14.9 GB above its input. The tail runs over row
  strips evaluated one by one, as SwinIR's does. A 1024² input peaks 13.20 GB above the weights for
  HAT ×4, HAT-L ×4, and Real-HAT-GAN ×4, from 19.07 GB.
- `NFKMLXColorizer` (`@objc`) — real colorization (Zhang et al. ECCV-16): eight VGG-style conv blocks
  (BatchNorm block ends; blocks 5–6 dilation 2) over the L channel predict a distribution over 313
  quantized ab bins; the annealed mean is the checkpoint's own `model_out` 1×1 conv (renamed
  `out_ab`), so no separate cluster file. `NFKLabColor` implements sRGB ↔ CIELAB (D65) in MLX ops,
  tested against CIE reference values (white L*=100, mid-gray L*=53.39) plus a full-gamut round-trip.
  Predicted ab recombines with the original full-resolution L, preserving luminance exactly. The
  factory sets `train(false)` so BatchNorm uses the checkpoint's running statistics.
  `Tools/colorizer-to-safetensors/convert.py` performs the complete `nn.Sequential` rename and the
  ConvTranspose axis swap (`[in,out,kH,kW]` → `[out,in,kH,kW]`), so the release loads directly —
  no remap is left to Swift. `+register` under `colorizer-eccv16`. Reference parity against the
  released eccv16 (ab cosine 0.9999999998, colorized sRGB cosine 0.9999971). The photograph is resized
  to 256 × 256 with Pillow's bicubic filter, as `resize_img` does, and the network reads that image's
  lightness. The ab resampling back is bilinear, as the reference's `nn.Upsample` and
  `postprocess_tens` are: nearest neighbour scored the ab prediction at 0.96, so
  this was a real defect. `abPrediction` exposes the network's output before the lightness
  goes back, so a parity failure says network or Lab conversion.
  `NFKMLXSiggraphColorizer` is the second released colorizer — a separate network, not a
  configuration of this one, and at reference parity against richzhang's own `siggraph17.py`
  (ab cosine 0.9999999999996, colorized 0.9999999999). It is 16 blocks (`model1…model10` plus `model8up`/`model9up`/`model10up` and
  the `model{3,2,1}short{8,9,10}` U-Net shortcuts), a **four-channel** input (L, an ab hint, and a
  hint mask), a `model_out` regression head emitting ab directly, and a 529-class `model_class`
  auxiliary head that only supervises training — the loader drops it. Blocks five and six **dilate**
  rather than downsample, and the downsampling elsewhere is a stride-2 **subsample**, not pooling.
  `remapReferenceKey` counts convolution slots per block because the encoder blocks open with a
  convolution while the decoder blocks open with a ReLU, so the same slot number means different
  layers. `+register` under `colorizer-siggraph17`; weights at
  `colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth`, converted with
  `Tools/colorizer-to-safetensors --passthrough` (the eccv16 rename does not apply). With an empty
  hint it colorizes automatically. The backend reads a hint image under `hintKey` (its CIELAB ab is
  the hint) and a grayscale mask under `hintMaskKey`; a hint with no mask applies everywhere, and a hint
  or a mask that is no image is refused. The network
  runs on the 256 × 256 Pillow-bicubic resize, as the eccv16 path does. The hint and the mask reduce to
  that grid by area: a cell is hinted where any of its pixels is, and its ab is the mask-weighted mean,
  so a single hinted pixel keeps its color. The predicted ab resizes back to the photograph bilinear. Forward, Lab math, bin softmax, hint gating, and round-trip tested.
  **Customization ships** at `full` for both (`NFKMLXColorizerTraining.swift`,
  `NFKMLXSiggraphColorizerTraining.swift`).
  - ECCV-16 trains as the `caffe` branch of richzhang/colorization at a1642d6 does (`train/`,
    `colorization_train_val_v2.prototxt`, `solver.prototxt`), measured by `run_reference.py eccv16_training`,
    which runs the reference's own Python training layers from `resources/caffe_traininglayers.py`.
    - `NFKMLXColorizerObjective` is the 313-bin cross-entropy on soft-encoded targets (the ten nearest bins of
      `pts_in_hull.npy`, σ 5), each pixel weighted by `PriorBoostLayer`'s factor (the ImageNet
      `prior_probs.npy` mixed half with uniform, γ 0.5) at its target's most likely bin, and zero on images
      whose ab never exceeds 5. Both tables are embedded.
    - `NFKMLXColorizer.referenceOptimizer()` is Caffe's `AdamSolver` as `solver.prototxt` sets it:
      `NFKMLXKerasAdam` at 3.16e-5, momenta 0.9 and 0.99, delta 1e-8 on the uncorrected root, and an L2 decay
      of 1e-3 on every convolution blob, biases included. `referenceSchedule(steps:)` places the ×0.316 steps
      at 215,000 and 430,000 of 500,000 iterations as fractions of the run.
    - The normalizations and the `out_ab` readout hold (`lr_mult: 0`). Caffe's `BatchNorm` still normalizes
      with each batch's statistics in training, and `NFKCaffeBatchNorm` is the type the trainer keeps on them.
      Every other normalization that trains nothing runs on its running statistics in a run.
    - The network reads lightness as `(L − 50)/100`, the parametrization of the PyTorch conversion the backend
      loads, where the Caffe network reads `L − 50`. The first convolution's weights are therefore 100 times
      Caffe's, and an Adam update moves that layer's output a hundredth as far as the Caffe solver's would.
      The oracle trains the same conversion, so the measurement holds the recipe to this parametrization.
    - A network built without weights seeds `out_ab` with the bin centers over 110, the readout the release
      carries; the test asserts the release's readout equals the centers within 1e-3.
    - Measured on the release, three 64-pixel images, the third gray: logits within 5.9e-7 of float64 (the
      reference's float32 5.4e-7), the losses equal to float64 within float32 rounding, and the logits'
      gradient within 2.5e-6. One of 196,608 `relu8_1` inputs lies 1.0e-6 from zero on the other side from
      float64, which moves every gradient below it by 1.1e-3 to 2.3e-3. With that side pinned, every gradient
      lands within 3.0e-6 of float64, the reference's float32 floor. The loss after one step is 1642.6655
      against float64's 1642.6628.
  - SIGGRAPH-17 trains as the regression phase of richzhang/colorization-pytorch at 66a1cb2 does, the last
    phase `scripts/train_siggraph.sh` runs, measured by `run_reference.py siggraph17_training`.
    - `NFKMLXSiggraphColorizer.trainingExample(_:hintProbability:seed:)` is `get_colorization_data`: the
      reference's CIELAB (`NFKColorizerTrainingLab`), the drop of images whose ab spans less than 5, and hint
      patches 1 to 9 pixels square at normally distributed positions holding the patch's mean ab, while a uniform
      draw stays under `1 − p` (`p` 0.125). The mask is centered at −0.5 and +0.5.
    - `NFKMLXSiggraphColorizerObjective` is 10× the L1 over a and b. The reference adds a cross-entropy on
      `model_class`, which reads the trunk through a `detach` in this phase and which the port does not carry,
      so every carried parameter's gradient is the L1's. The classification phases train that head and are
      not shipped.
    - The optimizer is `torch.optim.Adam` at 1e-5 with no decay, at a constant rate (`--niter_decay 0`).
    - Measured on the release, three 96-pixel images, the third gray, with the reference's numpy draws
      replayed: the input within 2.7e-7, the prediction within 7.6e-7 of float64 (the reference's float32
      8.3e-7), the L1 equal, every gradient within twice the reference's float32 distance from float64 (the
      first convolution's 1.0e-3 where the reference's float32 lands 6.9e-3 away), and the L1 after one step
      4.536028 against float64's 4.536023.
    - The training mask and the inference mask differ in the references themselves. colorization-pytorch
      trains on a mask centered at ±0.5, so no hint is −0.5. The colorizers package's `siggraph17.py`, which
      the backend matches at parity, feeds 0 for no hint and 1 for a hint. The released network was trained
      on the centered mask. The backend keeps the colorizers package's convention, so a fine-tuned network
      reads the same mask the release reads at inference.
- `NFKMLXDDColor` (`@objc`) — the modern colorizer beside the 2016 and 2017 ports (`DDColor`, piddnad,
  Apache-2.0): automatic colorization, an image's lightness in and two chroma channels out. Three
  parts. A **ConvNeXt-L encoder** (depths [3, 3, 27, 3], widths [192, 384, 768, 1536]) whose four stage
  outputs are hooked. A **spectral-normalized U-Net decoder**: three `UnetBlockWide` blocks, each
  shuffling the deeper path up through a `CustomPixelShuffle_ICNR` and concatenating the hooked skip
  through its own BatchNorm, then a last pixel shuffle at scale 4 producing the pixel embedding. A
  **Mask2Former-style color decoder**: 100 learned color queries cross-attend to the three U-Net stage
  outputs in turn over nine layers (cross-attention first, then self-attention, then a feed-forward,
  all post-norm), and the decoded queries dot against the pixel embedding to make one color attention
  map each. A final 1×1 convolution reads those maps beside the input and emits the two chroma
  channels. Four facts are load-bearing. The reference's `forward_features` calls each `norm{i}` for
  its hook's side effect only (the assignment back to `x` is commented out), so the hooked feature is
  the normalized stage output while the trunk carries the un-normalized one forward; normalizing the
  trunk instead is a quiet change to every later stage. The convolutions are **spectral-normalized**:
  `nn.utils.spectral_norm` stores `weight_orig` beside the power-iteration vectors `weight_u` and
  `weight_v`, and in eval mode divides the weight by `uᵀ W v` using the vectors as stored rather than
  iterating again; the loader fuses that, as the weight-norm fusions elsewhere in the package do for
  `g·v/‖v‖`. `custom_conv_layer` builds an `nn.Sequential`, so a ReLU slot still consumes its index:
  the BatchNorm that follows an activation lands at index 2, and one with no activation before it
  lands at 1. Those Sequentials are held as `[Module]` arrays rather than named properties, because
  MLX parses a numeric `@ModuleInfo` key as an array index and aborts the process when the
  checkpoint's list meets a child module; that happened during the port, it is the hazard
  `mlx-runtime-gotchas.md` documents, and a `[Module]` array is what those keys are for. The pixel
  shuffle carries the checkerboard remedy from "Super-Resolution using Convolutional Neural Networks
  without Any Checkerboard Artifacts": a replication pad of (1, 0, 1, 0) then a 2×2 average pool at
  stride 1. Lightness comes from the caller's own image at full resolution and only chroma is
  predicted, so luminance is preserved exactly, the convention the two older colorizers here follow;
  the model normalizes its three-channel input with ImageNet statistics inside its own forward. The
  backend prepares the input as the inference script does: the photograph resized bilinear to 512, the
  lightness of that resize as a gray image, and the predicted chroma resized back by nearest neighbor
  (`F.interpolate`'s default).
  `NFKMLXDDColorVariant` (`.modelscope`, `.paper`, `.artistic`) selects the release, and every factory
  honors it: `backendWithWeightsURL:error:`, `backendWithVariant:weightsURL:error:`, the two download
  peers, and the two async peers. It runs through the shared `NFKMLXModuleBackend` (`NFKInputImage`
  in, `NFKOutputImage` out), as the other colorizers do. `register()` registers `ddcolor`,
  `ddcolor-paper`, and `ddcolor-artistic`, from `NFKMLXReferenceModels.registerAll`. Coverage: 573
  built parameters, all loaded; 31 released tensors deliberately dropped (the power-iteration vectors
  the fusion consumes, the encoder's classification head and its pooled norm, the normalization
  buffers the port applies itself, and the BatchNorm step counters); 0 unaccounted. Reference parity
  against the authors' own `DDColor` on the released `ddcolor_modelscope.pth`, first numeric run:
  hooked encoder features 0.9999999999961443, 0.9999999999975543, 0.999999999986007, and
  0.9999999999450404; U-Net stage outputs 0.9999999998703757, 0.9999999998944228, and
  0.9999999999032585; pixel embedding 0.9999999999013038; color attention maps 0.9999999998470392;
  chroma 0.9999999998455213. Oracle `run_reference.py ddcolor --checkpoint <release .pth>` under the
  existing `llm` oracle environment, which gained `scikit-image`. The reference is not in
  transformers, so `IK_DDCOLOR_SRC` holds the cloned repository's `basicsr/` directory
  (`ddcolor_arch.py` plus `ddcolor_arch_utils/`), and the oracle stubs basicsr's registry so the
  import stays to the architecture itself. It records the prepared gray pixels, the lightness, the
  four hooked encoder features, the three U-Net stage outputs, the pixel embedding, the color
  attention maps, and the chroma. Weights `piddnad/DDColor-models` (Apache-2.0):
  `ddcolor_modelscope.pth`, `ddcolor_paper.pth`, `ddcolor_artistic.pth`, under `IK_VAL_DDCOLOR` and
  `IK_PARITY_DDCOLOR`.
  Customization: offline. piddnad/DDColor at 2adb63f (`options/train/train_ddcolor.yml`) trains the
  generator against a `DynamicUNetDiscriminator` at GAN weight 1.0, beside L1 on the chroma (0.1),
  VGG16-BN perceptual (5.0), and colorfulness (0.5), and no release holds the discriminator's weights.
  The offline route trains in Python and loads the result through the ordinary factory.
