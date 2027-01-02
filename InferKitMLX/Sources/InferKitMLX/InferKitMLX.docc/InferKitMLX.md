# ``InferKitMLX``

MLX-backed inference on Apple Silicon — a gallery of ready-to-run models across image, video, audio,
language, and generative diffusion, plus bring-your-own-model backends, all behind the InferKit contract.

@Metadata {
    @DisplayName("InferKitMLX")
}

## Overview

This companion adds [MLX](https://github.com/ml-explore/mlx-swift)-backed inference on top of the
InferKit core. It keeps MLX out of the core, so the core stays cross-platform and dependency-free while
this package targets Apple Silicon (macOS 14 / iOS 17). Every model adopts the same `NFKInferenceBackend`
protocol, so an InferKit consumer runs an MLX model exactly like any other backend.

Three ways to use it:

- **Shipped models** — sixty-plus real models, each implemented in `MLXNN` and measured against its
  reference implementation on the released weights, each with a public `@objc` factory. See
  <doc:ModelGallery> for what each does and <doc:ModelIndex> for the class, configuration, and a
  construction line to copy.
- **Generative pipelines** — Stable Diffusion, Z-Image, and SANA text-to-image; LTX-Video and Wan
  text-to-video; on-device language models (Qwen3, Qwen3.5, Gemma 3, Gemma 3n, Gemma 4, DeepSeek V4 and V4.1, any dense GGUF); and
  MiniMax Music 3 text-to-music. See <doc:DiffusionAndSchedulers> and ``NFKMLXLanguageBackend``.
- **Bring your own** — supply an MLX forward closure and let a base backend handle the InferKit contract
  and the image/audio bridge. See <doc:BringYourOwnBackends>.

```swift
import InferKit
import InferKitMLX

// A shipped model through its @objc factory (nil weights → random init, useful for wiring/tests):
let upscaler = try NFKMLXRealESRGAN.backend(variant: .x4, weightsURL: weightsURL)
let result = try upscaler.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: cgImage]))

// A language model from a downloaded Hugging Face release directory:
let llm = try NFKMLXLanguage.backend(directoryURL: releaseDirectory)
let reply = try llm.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Explain diffraction."])).text
```

Weights are downloaded at runtime, not bundled — for size, licensing, and update reasons. See
<doc:WeightsAndConversion>.

![The InferKitMLX model gallery grouped by modality: image, video, audio, generation, and language.](model-gallery)

### Activating core capabilities

Linking this package ships three dynamic-backend providers, so core capabilities light up with no
registration:

- ``NFKStableDiffusionProvider`` → the core's `stable-diffusion` capability (``NFKMLXBackend``, SD 1.5:
  the ungated release, so it activates with no credential).
- ``NFKMLXWhisperProvider`` → the core's `transcription` capability (`NFKMLXWhisper`).
- ``NFKMLXTranslationProvider`` → the core's `translation` capability (M2M-100 when its release is cached).

### Sizing a model against the machine

``NFKMLXModelSizing`` counts a decoder's parameters from its geometry before anything is allocated,
measures the machine's memory bandwidth, and answers whether a release fits the working set — and at
what context window. ``NFKMLXGPU`` reports what the machine has and sets standing cache and memory
limits.

### Building a model with load options

`NFKModelCatalog`'s `backendForModelIdentifier:options:error:` builds any MLX model from its identifier and
the load options a user chose, through ``NFKMLXModelDescriptors/backend(for:)``. The registry takes the
same `NFKModelLoadOption*` keys in ``NFKMLXModelRegistry/backend(named:weightsURL:options:)``, and a Swift
factory reads them through ``NFKMLXLoadOptions``: the residency, the precision, a runtime weight
quantization of the language decoders to 2 to 8 bits, the context length and cache settings, and a draft
model. A quantized decoder holds less memory and approximates the published weights. A backend built
from a location unloads and builds again with the same options, and its `loadOptionValues` reports them.

### Freeing a model's memory

A backend that ``NFKMLXModelRegistry``, ``NFKMLXHub``, or an asynchronous download factory builds from
a weights file or a release directory implements the core protocol's `unload`, `isLoaded`,
`residentByteCount`, and `peakByteCount`. The module, matting, speech, generation, and language
backends unload in place and keep their class. Any other model arrives wrapped in an
``NFKMLXReloadableBackend``, whose `wrappedBackend` reaches the model's own class while it is loaded and
is nil while it is unloaded. A backend built by a direct synchronous factory call reloads only when it is
wrapped in an ``NFKMLXReloadableBackend``. An unload frees the model's arrays and returns MLX's cache when
no other run or load is in flight; the next run loads the model again. `residentByteCount` is the rise in
MLX's active memory over the load, and `peakByteCount` the peak above where the load started. That load
reads local files only and makes no network request. When the model's files were removed, the run fails
with ``NFKMLXReloadError/modelFilesRemoved``; once a download puts the files back, the next run loads
them.

The figures have three limits:

- The peak is one reading for the whole process, so overlapping loads and runs fall into each other's
  figures.
- Arrays a loader leaves lazy for the first run are not counted.
- The cache release sees only the runs and loads of these backends, not MLX work a caller runs itself.

## Topics

### Concepts

- <doc:ModelGallery>
- <doc:ModelIndex>
- <doc:BringYourOwnBackends>
- <doc:DiffusionAndSchedulers>
- <doc:WeightsAndConversion>

### Image → image

- ``NFKMLXRealESRGAN``
- ``NFKMLXSwinIR``
- ``NFKMLXSwinIRNet``
- ``NFKMLXHAT``
- ``NFKMLXHATNet``
- ``NFKMLXSuperResolutionData``
- ``NFKMLXSuperResolutionTrainable``
- ``NFKMLXSuperResolutionFineTuneOptions``
- ``NFKMLXNAFNet``
- ``NFKMLXZeroDCE``
- ``NFKMLXZeroDCEPlus``
- ``NFKMLXStyleTransfer``
- ``NFKMLXAdaIN``
- ``NFKMLXColorizer``
- ``NFKMLXSiggraphColorizer``
- ``NFKMLXDDColor``
- ``NFKMLXDDColorVariant``
- ``NFKMLXLaMa``
- ``NFKMLXStableDiffusionInpaint``
- ``NFKMLXTAESD``

### Image → 3D object

- ``NFKMLXTripoSR``
- ``NFKMLXTripoSRBackend``
- ``NFKMLXTripoSRNet``
- ``NFKMLXTripoSRConfiguration``
- ``NFKMLXTripoSRParameterKey``
- ``NFKMLXTripoSROptions``
- ``NFKMLXStableFast3D``
- ``NFKMLXStableFast3DBackend``
- ``NFKMLXStableFast3DNet``
- ``NFKMLXStableFast3DConfiguration``
- ``NFKMLXStableFast3DParameterKey``
- ``NFKMLXStableFast3DOutputKey``
- ``NFKMLXStableFast3DOptions``
- ``NFKMLXStableFast3DReconstruction``
- ``NFKMLXStableFast3DGeometry``
- ``NFKMLXTetrahedralGrid``
- ``NFKMLXSPAR3D``
- ``NFKMLXSPAR3DBackend``
- ``NFKMLXSPAR3DPointDiffusionNet``
- ``NFKMLXSPAR3DNet``
- ``NFKMLXSPAR3DEstimatorNet``
- ``NFKMLXSPAR3DConfiguration``
- ``NFKMLXSPAR3DSchedule``
- ``NFKMLXSPAR3DStep``
- ``NFKMLXSPAR3DMaterials``
- ``NFKMLXSPAR3DOutputKey``
- ``NFKMLXSPAR3DOptions``
- ``NFKMLXSPAR3DReconstruction``
- ``NFKMLXTrellisFactory``
- ``NFKMLXTrellisBackend``
- ``NFKMLXTrellisVariant``
- ``NFKMLXTrellisParameterKey``
- ``NFKMLXTrellisPipeline``
- ``NFKMLXTrellisConfiguration``
- ``NFKMLXTrellisSampling``
- ``NFKMLXTrellisOutputs``
- ``NFKMLXTrellisResult``
- ``NFKMLXTrellisFlowWeights``
- ``NFKMLXTrellis``
- ``NFKMLXTrellisImageEncoder``
- ``NFKMLXTrellisStructureFlow``
- ``NFKMLXTrellisStructureDecoder``
- ``NFKMLXTrellisLatentFlow``
- ``NFKMLXTrellisMeshDecoder``
- ``NFKMLXTrellisGaussianDecoder``
- ``NFKMLXHi3DGenFactory``
- ``NFKMLXHi3DGenBackend``
- ``NFKMLXTripoSGFactory``
- ``NFKMLXTripoSGBackend``
- ``NFKMLXTripoSGVariant``
- ``NFKMLXTripoSGParameterKey``
- ``NFKMLXTripoSGPipeline``
- ``NFKMLXTripoSGLoadOptions``
- ``NFKMLXTripoSGPrecision``
- ``NFKMLXTripoSGExtraction``
- ``NFKMLXTripoSGConfiguration``
- ``NFKMLXTripoSGSampling``
- ``NFKMLXTripoSGCondition``
- ``NFKMLXTripoSGTransformer``
- ``NFKMLXTripoSGAutoencoder``
- ``NFKMLXTripoSGEncoder``
- ``NFKMLXTripoSGDecoder``
- ``NFKMLXMIDI3DFactory``
- ``NFKMLXMIDI3DBackend``
- ``NFKMLXMIDI3DParameterKey``
- ``NFKMLXMIDI3DPipeline``
- ``NFKMLXMIDI3DCondition``
- ``NFKMLXMIDI3DImageEncoder``
- ``NFKMLXMIDI3DImageEncoderConfiguration``
- ``NFKMLXMIDI3DTraining``
- ``NFKMLXMIDI3DTrainingScene``
- ``NFKMLXMIDI3DFineTuning``
- ``NFKMLXMIDI3DFineTuneOptions``
- ``NFKMLXTripoSGInstanceGroup``
- ``NFKMLXDinov2``
- ``NFKMLXDinov2Model``
- ``NFKMLXDinov2Configuration``

### Image → map (depth & segmentation)

- ``NFKMLXDepthAnything``
- ``NFKMLXDepthAnything3``
- ``NFKMLXDepth3Estimator``
- ``NFKMLXDepth3Camera``
- ``NFKMLXMarigold``
- ``NFKMLXMarigoldObjective``
- ``NFKMLXMarigoldTrainingExample``
- ``NFKMLXMarigoldExampleReader``
- ``NFKMLXMarigoldFineTuneOptions``
- ``NFKMLXLatentTrainable``
- ``NFKMLXStableNormal``
- ``NFKMLXStableNormalBackend``
- ``NFKMLXStableNormalNet``
- ``NFKMLXSDControlNetVAE``
- ``NFKSDControlResiduals``
- ``NFKMLXSegFormer``
- ``NFKMLXDeepLab``
- ``NFKMLXBiSeNet``
- ``NFKMLXBiSeNetV2``
- ``NFKMLXBiSeNetV2Net``
- ``NFKMLXBiSeNetV2Trainable``
- ``NFKMLXBiSeNetV2FineTuneOptions``

### Matting, segmentation & faces

- ``NFKMLXU2Net``
- ``NFKMLXISNet``
- ``NFKMLXU2NetNet``
- ``NFKMLXISNetNet``
- ``NFKMLXMatteTrainingExample``
- ``NFKMLXMatteTrainable``
- ``NFKMLXSideMapObjective``
- ``NFKMLXMatteFineTuneOptions``
- ``NFKMLXBiRefNetModel``
- ``NFKMLXBiRefNetConfiguration``
- ``NFKMLXBiRefNetTask``
- ``NFKMLXBiRefNetObjective``
- ``NFKMLXBiRefNetFineTuneOptions``
- ``NFKMLXRVM``
- ``NFKMLXRVMNet``
- ``NFKMLXRVMFootage``
- ``NFKMLXRVMTrainingClip``
- ``NFKMLXRVMObjective``
- ``NFKMLXRVMStage``
- ``NFKMLXRVMTrainable``
- ``NFKMLXRVMFineTuneOptions``
- ``NFKMLXMODNet``
- ``NFKMLXMODNetNet``
- ``NFKMLXMODNetTrainingExample``
- ``NFKMLXMODNetObjective``
- ``NFKMLXMODNetConsistencyObjective``
- ``NFKMLXBiRefNet``
- ``NFKMLXSAM``
- ``NFKMLXSAM2``
- ``NFKMLXSAM2TrackerNet``
- ``NFKMLXSAM2TrackerSession``
- ``NFKMLXSAM2Variant``
- ``NFKMLXSAM2Release``
- ``NFKMLXSAM3``
- ``NFKMLXSAM3ImageModel``
- ``NFKMLXSAM3VisionNet``
- ``NFKMLXSAM3TextNet``
- ``NFKMLXSAM3DetectorNet``
- ``NFKMLXSAM3Detection``
- ``NFKMLXCodeFormer``
- ``NFKMLXPhotoFaceBackend``
- ``NFKMLXFaceAlignment``
- ``NFKMLXRetinaFace``
- ``NFKMLXRetinaFaceDetector``
- ``NFKMLXVisionFaceDetector``

### Detection & pose

- ``NFKMLXYOLO``
- ``NFKMLXYOLOGenerations``
- ``NFKMLXYOLOGenerationBackend``
- ``NFKMLXRTDetr``
- ``NFKMLXRTDetrSamplingMethod``
- ``NFKMLXRFDetr``
- ``NFKMLXRFDetrSegmentation``
- ``NFKMLXRFDetrSegmentationBackend``
- ``NFKMLXRFDetrSegmentationVariant``
- ``NFKMLXRFDetrSegmentationNet``
- ``NFKMLXRFDetrSegmentationHead``
- ``NFKMLXTableTransformer``
- ``NFKMLXTableTransformerSizing``
- ``NFKMLXTableTransformerBackend``
- ``NFKMLXTableTransformerProcessor``
- ``NFKMLXGroundingDINO``
- ``NFKMLXGroundingDINOVariant``
- ``NFKMLXGroundingDINOParameterKey``
- ``NFKMLXGroundedSegmentation``
- ``NFKMLXPose``
- ``NFKMLXVitPose``
- ``NFKMLXVitPoseBackend``
- ``NFKMLXVitPoseVariant``
- ``NFKMLXVitPoseDecoder``
- ``NFKMLXVitPoseNet``
- ``NFKMLXPoseNet``
- ``NFKMLXPoseTrainingPicture``
- ``NFKMLXPoseTrainingExample``
- ``NFKMLXPoseSkeleton``
- ``NFKMLXPoseTrainable``
- ``NFKMLXHeatmapObjective``
- ``NFKMLXPoseFineTuneOptions``

### Embeddings & reranking

- ``NFKMLXCLIP``
- ``NFKMLXSigLIP2``
- ``NFKMLXQwen3Embedding``
- ``NFKMLXEmbeddingGemma``
- ``NFKMLXTextEmbeddingBackend``
- ``NFKMLXModernBERTReranker``
- ``NFKMLXModernBertRerankerNet``
- ``NFKMLXModernBERTTrainingPair``
- ``NFKMLXModernBERTTrainable``
- ``NFKMLXModernBERTObjective``
- ``NFKMLXModernBERTFineTuneOptions``
- ``NFKMLXLaya``
- ``NFKMLXLayaBackend``
- ``NFKMLXLayaVariant``
- ``NFKMLXLayaTokenizer``
- ``NFKMLXLayaPrompt``
- ``NFKMLXOpenJevDeBERTa``
- ``NFKMLXOpenJev``
- ``NFKMLXOpenJevVariant``
- ``NFKMLXOpenJevRelease``
- ``NFKMLXPplxDecider``
- ``NFKMLXPplxDeciderVariant``
- ``NFKMLXPplxDeciderConfiguration``
- ``NFKMLXPplxDeciderPrompt``
- ``NFKMLXPplxDeciderSequence``
- ``NFKMLXDecisionBackend``
- ``NFKMLXDecisionModel``
- ``NFKMLXDecisionTokenizer``
- ``NFKMLXQwen3VLEmbedder``
- ``NFKMLXQwen3VLReranker``
- ``NFKMLXChronos``
- ``NFKMLXChronosNet``
- ``NFKMLXChronosObjective``
- ``NFKMLXChronosTrainable``
- ``NFKMLXChronosFineTuneOptions``
- ``NFKMLXTimesFM``
- ``NFKMLXTimesFMForecast``
- ``NFKMLXTimesFMForecastOptions``

### Language models

- ``NFKMLXLanguage``
- ``NFKMLXLanguageBackend``
- ``NFKMLXGenerationOptions``
- ``NFKMLXGenerationParameterKey``
- ``NFKMLXReasoningFormat``
- ``NFKMLXToolCallFormat``
- ``NFKMLXKeyValueCache``
- ``NFKMLXPromptCache``
- ``NFKMLXSpeculativeReport``
- ``NFKMLXJSONConstraint``
- ``NFKMLXJSONSchemaConstraint``
- ``NFKMLXJSONSchema``
- ``NFKMLXChoiceConstraint``
- ``NFKMLXVocabulary``
- ``NFKMLXQwen4Exp``
- ``NFKMLXQwen4ExpNet``
- ``NFKMLXHybridLanguage``
- ``NFKMLXHybridLanguageNet``
- ``NFKMLXHybridAttention``
- ``NFKMLXDecoderBackend``
- ``NFKMLXGemma3``
- ``NFKMLXShieldGemma2``
- ``NFKMLXShieldGemma2Backend``
- ``NFKMLXT5Gemma2``
- ``NFKMLXT5Gemma2Net``
- ``NFKMLXT5Gemma2Backend``
- ``NFKMLXGemma3n``
- ``NFKMLXGemma3Backend``
- ``NFKMLXGemma3Language``
- ``NFKMLXGemma3Net``
- ``NFKMLXGemma3Configuration``
- ``NFKMLXGemma3Cache``
- ``NFKMLXGemmaLanguage``
- ``NFKMLXGemmaBackend``
- ``NFKMLXDeepSeek``
- ``NFKMLXDeepSeekBackend``
- ``NFKMLXDeepSeekCache``
- ``NFKMLXDeepSeekPaging``
- ``NFKMLXDeepSeekPagingMode``
- ``NFKMLXDeepSeekLoadOptions``
- ``NFKMLXDeepSeekExpertStore``
- ``NFKMLXMappedFile``
- ``NFKMLXSafetensors``
- ``NFKMLXSafetensorsEntry``
- ``NFKMLXDeepSeekImageProcessor``
- ``NFKMLXDeepSeekImageStack``
- ``NFKMLXDeepSeekDraftStack``
- ``NFKMLXDeepSeekVisionNet``
- ``NFKMLXDeepSeekAligner``
- ``NFKMLXMamba``
- ``NFKMLXMambaBackend``
- ``NFKMLXMamba2Net``
- ``NFKMLXGraniteHybrid``
- ``NFKMLXGraniteBackend``
- ``NFKMLXNemotronH``
- ``NFKMLXNemotronBackend``
- ``NFKMLXGemma2``
- ``NFKMLXGemma2Net``
- ``NFKMLXT5Encoder``
- ``NFKMLXRoPEScaling``
- ``NFKMLXModelSizing``
- ``NFKMLXModelFit``

### Translation

- ``NFKMLXMarian``
- ``NFKMLXMarianTranslator``
- ``NFKMLXM2M100``
- ``NFKMLXM2M100Variant``
- ``NFKMLXM2M100Translator``
- ``NFKMLXNLLB``
- ``NFKMLXNLLBVariant``
- ``NFKMLXNLLBTranslator``
- ``NFKMLXMADLAD``
- ``NFKMLXMADLADConfiguration``
- ``NFKMLXMADLADTranslator``
- ``NFKMLXTranslateGemma``
- ``NFKMLXTranslateGemmaTranslator``
- ``NFKMLXSeedX``
- ``NFKMLXSeedXTranslator``
- ``NFKMLXSeedXVariant``
- ``NFKMLXHYMT``
- ``NFKMLXHYMTTranslator``
- ``NFKMLXHYMTRelease``
- ``NFKMLXHYMTVariant``
- ``NFKMLXTranslationRefiner``
- ``NFKMLXTranslationBackend``
- ``NFKMLXTranslationParameterKey``
- ``NFKMLXTranslator``
- ``NFKMLXSeq2SeqConfiguration``
- ``NFKMLXSeq2SeqCache``
- ``NFKMLXSeq2SeqDecoding``
- ``NFKMLXSeq2SeqDecoder``
- ``NFKMLXSeq2SeqDecodable``
- ``NFKMLXSentencePieceModel``
- ``NFKMLXSentencePieceSegmenter``
- ``NFKMLXSentencePieceTokenizer``

### Vision-language

- ``NFKMLXSmolVLM``
- ``NFKMLXSigLIPNet``
- ``NFKMLXSmolVLMConnector``
- ``NFKMLXFlorence2``
- ``NFKMLXFlorence2Net``
- ``NFKMLXFlorence2VisionNet``
- ``NFKMLXFlorence2Projector``
- ``NFKMLXFlorence2Backend``
- ``NFKMLXFlorence2Processor``
- ``NFKMLXTrOCR``
- ``NFKMLXTrOCRNet``
- ``NFKMLXTrOCRVisionNet``
- ``NFKMLXTrOCRBackend``
- ``NFKMLXTrOCRProcessor``
- ``NFKMLXSa2VA``
- ``NFKMLXSa2VANet``
- ``NFKMLXSa2VAVisionNet``
- ``NFKMLXSa2VABackend``
- ``NFKMLXSa2VAProcessor``
- ``NFKMLXSa2VAConfiguration``
- ``NFKMLXSa2VATemplate``
- ``NFKMLXSa2VAQwen``
- ``NFKMLXSa2VAQwenNet``
- ``NFKMLXSa2VALLaVA``
- ``NFKMLXSa2VALLaVANet``
- ``NFKMLXInternLM2Tokenizer``
- ``NFKMLXPhi4MM``
- ``NFKMLXPhi4MMModel``
- ``NFKMLXPhi4MMImageNet``
- ``NFKMLXPhi4MMAudioNet``
- ``NFKMLXPhi4MMImageProcessor``
- ``NFKMLXPhi4MMAudioFeatures``
- ``NFKMLXPhi4MMImageInput``
- ``NFKMLXPhi4MMAudioInput``
- ``NFKMLXPhi4MMBackend``
- ``NFKMLXBagel``
- ``NFKMLXBagelNet``
- ``NFKMLXBagelConfiguration``
- ``NFKMLXBagelContext``
- ``NFKMLXBagelImageOptions``
- ``NFKMLXBagelGuidanceRenormalization``
- ``NFKMLXBagelParameterKey``
- ``NFKMLXGemma3Model``
- ``NFKMLXGemma3VisionNet``
- ``NFKMLXGemma3MultimodalProjector``
- ``NFKMLXGemma3ImageProcessor``
- ``NFKMLXGemma3Tokens``
- ``NFKMLXQwen3VL``
- ``NFKMLXQwen3VLVisionNet``
- ``NFKMLXQwen25VLVisionNet``
- ``NFKMLXQwen25VLVisionConfiguration``
- ``NFKMLXMRoPELayout``
- ``NFKMLXPixtral``
- ``NFKMLXPixtralVisionNet``
- ``NFKMLXPixtralConnector``
- ``NFKMLXPixtralImageProcessor``
- ``NFKMLXGemma4VisionNet``
- ``NFKMLXGemma4UnifiedNet``
- ``NFKMLXGemma4AudioNet``
- ``NFKMLXGemma4ImageProcessor``
- ``NFKMLXGemma4AudioFeatureExtractor``
- ``NFKMLXGemma4MultimodalEmbedder``
- ``NFKMLXGemma4Fusion``
- ``NFKMLXGemma4ConditionalGeneration``

### Video

- ``NFKMLXRIFE``
- ``NFKMLXRIFEv4``
- ``NFKMLXRAFT``
- ``NFKMLXRAFTNet``
- ``NFKMLXRAFTStage``
- ``NFKMLXRAFTTrainable``
- ``NFKMLXRAFTFineTuneOptions``
- ``NFKMLXFlowField``
- ``NFKMLXFlowTrainingExample``
- ``NFKMLXVideoSR``
- ``NFKMLXVideoSRNet``
- ``NFKMLXVideoSRTrainable``
- ``NFKMLXVideoSRFineTuneOptions``
- ``NFKMLXVJEPA2``
- ``NFKMLXVJEPA2Configuration``
- ``NFKMLXVJEPA2Backend``
- ``NFKMLXCosmosTokenizer``
- ``NFKMLXCosmosTokenizerVariant``
- ``NFKMLXCosmosTokenizerConfiguration``
- ``NFKMLXCosmosTokenizerNet``
- ``NFKMLXCosmosTokenizerBackend``
- ``NFKMLXCosmosTokenizerCode``
- ``NFKMLXCosmosFSQ``
- ``NFKMLXSDUpscaler``
- ``NFKMLXSDUpscalerObjective``
- ``NFKMLXSDUpscalerTrainingExample``
- ``NFKMLXSDUpscalerExampleReader``
- ``NFKMLXSDUpscalerFineTuneOptions``
- ``NFKMLXVideoBackend``
- ``NFKMLXVideoFile``

### Audio → audio

- ``NFKMLXDemucs``
- ``NFKMLXHTDemucs``
- ``NFKMLXConvTasNet``
- ``NFKMLXDenoiser``
- ``NFKMLXMPSENet``
- ``NFKMLXGTCRN``
- ``NFKMLXSGMSE``
- ``NFKMLXStoRM``
- ``NFKMLXSGMSEFineTuneOptions``
- ``NFKMLXMossFormer2SENet``
- ``NFKMLXMossFormer2SRNet``
- ``NFKMLXDeepFilterNet``
- ``NFKMLXDeepFilterNetFactory``
- ``NFKMLXDeepFilterNetFineTuneOptions``
- ``NFKMLXVoiceRestore``
- ``NFKMLXResembleEnhance``
- ``NFKMLXMetricGANPlus``
- ``NFKMLXCMGAN``
- ``NFKMLXFRCRN``
- ``NFKMLXNUWave2``
- ``NFKMLXApollo``
- ``NFKMLXDAC``
- ``NFKMLXSNAC``
- ``NFKMLXBigVGAN``
- ``NFKMLXBigVGANBackend``
- ``NFKMLXMimi``
- ``NFKMLXMimiBackend``
- ``NFKMLXMimiNet``
- ``NFKMLXBasicPitch``
- ``NFKMLXBasicPitchBackend``
- ``NFKMLXAllInOne``
- ``NFKMLXAllInOneBackend``
- ``NFKMLXBarTracker``
- ``NFKMLXMuScriptor``
- ``NFKMLXMuScriptorBackend``
- ``NFKMLXMuScriptorVariant``
- ``NFKMLXMuScriptorParameterKey``
- ``NFKMLXMuScriptorNet``
- ``NFKMLXHFTTransformer``
- ``NFKMLXHFTTransformerBackend``
- ``NFKMLXHFTTransformerNet``
- ``NFKMLXHFTTransformerExample``
- ``NFKMLXHFTTransformerObjective``
- ``NFKMLXHFTTransformerTrainable``
- ``NFKMLXHFTTransformerFineTuneOptions``

### Audio → text & labels

- ``NFKMLXWhisper``
- ``NFKMLXParakeet``
- ``NFKMLXNemotronASR``
- ``NFKMLXNemotronASRBackend``
- ``NFKMLXNemotronASRTokenizer``
- ``NFKMLXGraniteSpeech``
- ``NFKMLXGraniteSpeechBackend``
- ``NFKMLXGraniteSpeechNet``
- ``NFKMLXVoxtral``
- ``NFKMLXVoxtralBackend``
- ``NFKMLXVoxtralNet``
- ``NFKMLXTekkenTokenizer``
- ``NFKMLXCanary``
- ``NFKMLXCanaryBackend``
- ``NFKMLXCanaryNet``
- ``NFKMLXCanaryTokenizer``
- ``NFKMLXWav2Vec2``
- ``NFKMLXWav2Vec2Backend``
- ``NFKMLXWav2Vec2Bert``
- ``NFKMLXWav2Vec2BertBackend``
- ``NFKMLXVAD``
- ``NFKMLXSileroVAD``
- ``NFKMLXAudioTagger``

### Text → speech

- ``NFKMLXTTS``
- ``NFKMLXVoice``
- ``NFKMLXFastSpeech2``
- ``NFKMLXFastSpeech2Net``
- ``NFKMLXFastSpeech2Objective``
- ``NFKMLXFastSpeech2Utterance``
- ``NFKMLXFastSpeech2Statistics``
- ``NFKMLXFastSpeech2Dropout``
- ``NFKMLXFastSpeech2Trainable``
- ``NFKMLXFastSpeech2Recording``
- ``NFKMLXFastSpeech2FineTuneOptions``
- ``NFKMLXG2PNet``
- ``NFKMLXPronunciation``
- ``NFKMLXNeuralG2PObjective``
- ``NFKMLXNeuralG2PFineTuneOptions``
- ``NFKMLXHiFiGAN``
- ``NFKMLXHiFiGANNet``
- ``NFKMLXKokoro``
- ``NFKMLXChatterbox``
- ``NFKMLXChatterboxTTS``
- ``NFKMLXChatterboxTrainingExample``
- ``NFKMLXChatterboxFineTuning``
- ``NFKMLXChatterboxFineTuneOptions``
- ``NFKMLXQwen3TTS``
- ``NFKMLXQwen3TTSNet``
- ``NFKMLXQwen3TTSCodec``
- ``NFKMLXQwen3TTSRelease``
- ``NFKMLXQwen3TTSParameterKey``
- ``NFKMLXPhonemizer``
- ``NFKMLXNeuralG2P``
- ``NFKMLXEspeakPhonemizer``

### Text → music

- ``NFKMLXMusic3``
- ``NFKMLXMusicBackend``

### Text → audio

- ``NFKMLXStableAudioGenerator``
- ``NFKMLXStableAudioParameterKey``
- ``NFKMLXStableAudioPipeline``
- ``NFKMLXStableAudioDiTNet``
- ``NFKMLXStableAudioDiTConfiguration``
- ``NFKMLXOobleckAutoencoderNet``
- ``NFKMLXOobleckConfiguration``
- ``NFKMLXStableAudioProjectionNet``
- ``NFKMLXStableAudioProjectionConfiguration``
- ``NFKMLXCosineDPMSolverScheduler``
- ``NFKMLXStableAudio``

### Text → image

- ``NFKMLXBackend``
- ``NFKMLXTextToImage``
- ``NFKMLXSDSampler``
- ``NFKMLXSDLoRA``
- ``NFKMLXSDPipeline``
- ``NFKMLXStableDiffusionModels``
- ``NFKMLXSDTextEncoder``
- ``NFKMLXSDPromptTokenizer``
- ``NFKMLXZImageGenerator``
- ``NFKMLXZImagePipeline``
- ``NFKMLXZImageTransformerNet``
- ``NFKMLXSANAPipeline``
- ``NFKMLXSANATransformerNet``
- ``NFKMLXSANAObjective``
- ``NFKMLXSANATrainable``
- ``NFKMLXSANATrainingExample``
- ``NFKMLXSANAFineTuneOptions``
- ``NFKMLXDCAutoencoderNet``
- ``NFKMLXIPAdapterImageProjection``
- ``NFKMLXIPAdapterAttention``
- ``NFKMLXIPAdapterNet``
- ``NFKMLXIPAdapterTrainingExample``
- ``NFKMLXIPAdapterDropRates``
- ``NFKMLXIPAdapterFineTuning``
- ``NFKMLXIPAdapterFineTuneOptions``

### Text → video

- ``NFKMLXLTXVideoGenerator``
- ``NFKMLXWanVideoGenerator``
- ``NFKMLXWanExpert``
- ``NFKMLXVideoInputKey``
- ``NFKMLXLTXPipeline``
- ``NFKMLXLTXVideoVAE``
- ``NFKMLXLTXVideoVAENet``
- ``NFKMLXLTXTransformer``
- ``NFKMLXLTXTransformerNet``
- ``NFKMLXLTXVideoObjective``
- ``NFKMLXLTXVideoSigmaSampler``
- ``NFKMLXLTXVideoTrainingExample``
- ``NFKMLXLTXVideoTrainable``
- ``NFKMLXLTX2Generator``
- ``NFKMLXLTX2Variant``
- ``NFKMLXLTX2ParameterKey``
- ``NFKMLXLTX2Pipeline``
- ``NFKMLXLTX2TransformerNet``
- ``NFKMLXLTX2ConnectorsNet``
- ``NFKMLXLTX2VideoDecoderNet``
- ``NFKMLXLTX2AudioDecoderNet``
- ``NFKMLXLTX2VocoderNet``
- ``NFKMLXLTX2DiffusionDecoder``
- ``NFKMLXLTX2DiffusionDecoderNet``
- ``NFKMLXLTX2DiffusionDecoderConfiguration``
- ``NFKMLXLTX2DiffusionDecoders``
- ``NFKMLXLTX2DecodeTiling``
- ``NFKMLXLTX2DecodeKeyframes``
- ``NFKMLXLTX2LatentUpsamplerNet``
- ``NFKMLXLTX2LatentUpsamplerConfiguration``
- ``NFKMLXLTX2LatentUpsamplers``
- ``NFKMLXLTX2DFR``
- ``NFKMLXLTX2DFRLayout``
- ``NFKMLXLTX2DFRSequence``
- ``NFKMLXLTX2DFRCondition``
- ``NFKMLXLTX2DFRResult``
- ``NFKMLXLTX2ImageCondition``
- ``NFKMLXLTX2AncestralScheduler``
- ``NFKMLXLTX2VideoCoordinates``
- ``NFKMLXLTX2LoRA``
- ``NFKMLXLTX2VideoEncoderNet``
- ``NFKMLXLTX2AudioEncoderNet``
- ``NFKMLXLTX2MelFrontEnd``
- ``NFKMLXLTX2DurationHeadNet``
- ``NFKMLXLTX2PromptEnhancer``
- ``NFKMLXLTX2Objective``
- ``NFKMLXLTX2SigmaSampler``
- ``NFKMLXLTX2TrainingExample``
- ``NFKMLXLTX2Trainable``
- ``NFKMLXWanPipeline``
- ``NFKMLXWanTransformerNet``
- ``NFKMLXWanVideoVAENet``
- ``NFKMLXWanAnimate``
- ``NFKMLXWanAnimateNet``
- ``NFKMLXWanAnimateKVCache``
- ``NFKMLXWanAnimateGenerator``
- ``NFKMLXWanAnimateTrainingExample``
- ``NFKMLXWanAnimateTrainingPreset``
- ``NFKMLXWanLoRA``
- ``NFKMLXWanTrainingPreset``
- ``NFKMLXWanObjective``
- ``NFKMLXWanSigmaSampler``
- ``NFKMLXWanSigmaDensity``
- ``NFKMLXWanTrainingDraw``
- ``NFKMLXWanLossWeighting``
- ``NFKMLXWanTrainingExample``
- ``NFKMLXWanLoRATargets``
- ``NFKMLXWanLoRAFormat``
- ``NFKMLXWanAnimateVariant``
- ``NFKMLXWanAnimatePipeline``
- ``NFKMLXWanAnimateSchedule``
- ``NFKMLXWanAnimateImageEncoderNet``
- ``NFKMLXWanAnimateImageEncoderConfiguration``
- ``NFKMLXWanFunGenerator``
- ``NFKMLXWanFunVariant``
- ``NFKMLXWanFunPipeline``
- ``NFKMLXWanFunConditions``
- ``NFKMLXWanCameraTrajectory``
- ``NFKMLXWanVACEConditions``
- ``NFKMLXWanS2VGenerator``
- ``NFKMLXWanS2VNet``
- ``NFKMLXWanS2VConfiguration``
- ``NFKMLXWanS2VTrainingExample``
- ``NFKMLXWanDancerGenerator``
- ``NFKMLXWanDancerNet``
- ``NFKMLXWanDancerConfiguration``
- ``NFKMLXWanDancerInputs``
- ``NFKMLXWanDancerClip``
- ``NFKMLXWanDancerMusic``
- ``NFKMLXWanDancerPicture``
- ``NFKMLXWanDancerKeyframeVideo``
- ``NFKMLXWanDancerTrainingExample``
- ``NFKMLXSkyReelsV2Generator``
- ``NFKMLXSelfForcingGenerator``
- ``NFKMLXKreaRealtimeGenerator``
- ``NFKMLXKreaRealtimeSession``
- ``NFKMLXSkyReelsV3ReferenceGenerator``
- ``NFKMLXSkyReelsV3ExtensionGenerator``
- ``NFKMLXSkyReelsV3ExtensionMode``
- ``NFKMLXSkyReelsV3AvatarGenerator``
- ``NFKMLXSkyReelsV3AvatarNet``
- ``NFKMLXQwenImageGenerator``
- ``NFKMLXQwenImage``
- ``NFKMLXQwenImageNet``
- ``NFKMLXQwenImageVAE``
- ``NFKMLXQwenImagePipeline``
- ``NFKMLXSD3Generator``
- ``NFKMLXSD3Pipeline``
- ``NFKMLXSD3TransformerNet``
- ``NFKMLXSD3ControlNetPipeline``
- ``NFKMLXSD3ControlNetNet``
- ``NFKMLXFlux``
- ``NFKMLXFluxTextEncoder``
- ``NFKMLXFluxPipeline``
- ``NFKMLXFluxTransformerNet``
- ``NFKMLXFlux2``
- ``NFKMLXFlux2TransformerNet``
- ``NFKMLXFlux2Pipeline``
- ``NFKMLXFlux2LatentCodec``
- ``NFKMLXFlux2TextEncoder``
- ``NFKMLXFlux2ReferenceCache``
- ``NFKMLXFlux3``
- ``NFKMLXFlux3TransformerNet``
- ``NFKMLXFlux3Configuration``
- ``NFKMLXFlux3Pipeline``
- ``NFKMLXFlux3TextEncoder``
- ``NFKMLXFlux3ParameterKey``
- ``NFKMLXFlux3Box``
- ``NFKMLXFlux3PromptUpsampler``
- ``NFKMLXFlux3PromptUpsampling``
- ``NFKMLXFlux3Objective``
- ``NFKMLXFlux3Trainable``
- ``NFKMLXFlux3TrainingExample``
- ``NFKMLXFluxControlNetPipeline``
- ``NFKMLXFluxControlNetNet``

### Bring-your-own backends

- ``NFKMLXModuleBackend``
- ``NFKMLXMattingBackend``
- ``NFKMLXTensorBackend``
- ``NFKMLXSpeechBackend``
- ``NFKMLXDiffusionBackend``

### Registry, download & discovery

- ``NFKMLXReferenceModels``
- ``NFKMLXModelRegistry``
- ``NFKMLXLoadOptions``
- ``NFKMLXModelDescriptors``
- ``NFKMLXHub``
- ``NFKMLXReloadableBackend``
- ``NFKMLXReloadError``
- ``NFKStableDiffusionProvider``
- ``NFKMLXTranslationProvider``
- ``NFKMLXWhisperProvider``
- ``NFKMLXTranscriptionParameterKey``

### Customizing a model

- ``NFKMLXTrainingEngine``
- ``NFKMLXTrainingImageFit``
- ``NFKMLXTrainingSettingKey``
- ``NFKMLXAdapterMerging``
- ``NFKMLXFineTune``
- ``NFKMLXTrainer``
- ``NFKMLXTrainingCheckpoint``
- ``NFKMLXTrainingStep``
- ``NFKMLXTrainingPrecision``
- ``NFKMLXChunkedProducts``
- ``NFKMLXGradientAccumulation``
- ``NFKMLXResumableOptimizer``
- ``NFKMLXAdam``
- ``NFKMLXSGD``
- ``NFKMLXTrainingCachePolicy``
- ``NFKMLXLearningRateSchedule``
- ``NFKMLXTrainingData``
- ``NFKMLXBatchSampler``
- ``NFKMLXGradientSafeConvolution``
- ``NFKMLXLoRA``
- ``NFKMLXLoRALinear``
- ``NFKMLXQuantizedLoRALinear``
- ``NFKMLXLoRAAdapter``
- ``NFKMLXZeroDCENet``
- ``NFKMLXZeroDCEObjective``
- ``NFKMLXZeroDCELoss``
- ``NFKMLXZeroDCEPlusNet``
- ``NFKMLXZeroDCEPlusObjective``
- ``NFKMLXSegFormerNet``
- ``NFKMLXSegFormerDropout``
- ``NFKMLXSegFormerObjective``
- ``NFKMLXSegFormerTrainable``
- ``NFKMLXDeepLabNet``
- ``NFKMLXDeepLabObjective``
- ``NFKMLXDeepLabTrainable``
- ``NFKMLXBiSeNetNet``
- ``NFKMLXBiSeNetObjective``
- ``NFKMLXBiSeNetTrainable``
- ``NFKMLXSAM2Objective``
- ``NFKMLXSAM2Trainable``
- ``NFKMLXSAM3Objective``
- ``NFKMLXSAM3Trainable``
- ``NFKMLXCosmosTokenizerObjective``
- ``NFKMLXCosmosTokenizerTrainable``
- ``NFKMLXGraniteSpeechExampleReader``
- ``NFKMLXGraniteSpeechTrainingExample``
- ``NFKMLXGraniteSpeechTrainable``
- ``NFKMLXGraniteSpeechFineTuning``
- ``NFKMLXGraniteSpeechFineTuneOptions``
- ``NFKMLXParakeetExampleReader``
- ``NFKMLXParakeetTrainingExample``
- ``NFKMLXParakeetTrainable``
- ``NFKMLXParakeetObjective``
- ``NFKMLXParakeetFineTuning``
- ``NFKMLXParakeetFineTuneOptions``
- ``NFKMLXGemma2ExampleReader``
- ``NFKMLXGemma2TrainingExample``
- ``NFKMLXGemma2FineTuning``
- ``NFKMLXGemma2FineTuneOptions``
- ``NFKMLXRFDetrBatch``
- ``NFKMLXRFDetrTarget``
- ``NFKMLXRFDetrPredictions``
- ``NFKMLXRFDetrMaskFactors``
- ``NFKMLXRFDetrTrainingOutputs``
- ``NFKMLXRFDetrTrainable``
- ``NFKMLXRFDetrObjective``
- ``NFKMLXRFDetrFineTuning``
- ``NFKMLXRFDetrFineTuneOptions``
- ``NFKMLXCanaryExampleReader``
- ``NFKMLXCanaryTrainingExample``
- ``NFKMLXCanaryTrainable``
- ``NFKMLXCanaryObjective``
- ``NFKMLXCanaryFineTuning``
- ``NFKMLXCanaryFineTuneOptions``
- ``NFKMLXVoxtralExampleReader``
- ``NFKMLXVoxtralTrainingExample``
- ``NFKMLXVoxtralTrainable``
- ``NFKMLXVoxtralFineTuning``
- ``NFKMLXVoxtralFineTuneOptions``
- ``NFKMLXQwen3VLNet``
- ``NFKMLXQwen3VLTrainingExample``
- ``NFKMLXQwen3VLTrainable``
- ``NFKMLXQwen3VLFineTuning``
- ``NFKMLXQwen3VLFineTuneOptions``
- ``NFKMLXSmolVLMTrainingExample``
- ``NFKMLXSmolVLMTrainable``
- ``NFKMLXSmolVLMFineTuning``
- ``NFKMLXSmolVLMFineTuneOptions``
- ``NFKMLXSDExampleReader``
- ``NFKMLXSDTrainingExample``
- ``NFKMLXSDRandomMask``
- ``NFKMLXSDTrainable``
- ``NFKMLXSDObjective``
- ``NFKMLXStableDiffusionFineTuning``
- ``NFKMLXStableDiffusionFineTuneOptions``
- ``NFKMLXSa2VAObjective``
- ``NFKMLXSa2VAExample``
- ``NFKMLXFlorence2Objective``
- ``NFKMLXTableTransformerNet``
- ``NFKMLXTableTransformerObjective``
- ``NFKMLXTableTransformerTrainable``
- ``NFKMLXGroundingDINONet``
- ``NFKMLXGroundingDINOConfiguration``
- ``NFKMLXGroundingDINOImageFeatures``
- ``NFKMLXGroundingDINOText``
- ``NFKMLXGroundingDINOOutput``
- ``NFKMLXGroundingDINOObjective``
- ``NFKMLXGroundingDINOTarget``
- ``NFKMLXGroundingDINOExample``
- ``NFKMLXGroundingDINOTrainable``
- ``NFKMLXTrOCRObjective``
- ``NFKMLXTrOCRTrainable``
- ``NFKMLXVJEPA2Net``
- ``NFKMLXVJEPA2Objective``
- ``NFKMLXVJEPA2Trainable``
- ``NFKMLXVJEPA2Processor``
- ``NFKMLXWav2Vec2Net``
- ``NFKMLXWav2Vec2Objective``
- ``NFKMLXWav2Vec2Trainable``
- ``NFKMLXWav2Vec2Tokenizer``
- ``NFKMLXWav2Vec2Processor``
- ``NFKMLXSpecAugment``
- ``NFKMLXWav2Vec2BertNet``
- ``NFKMLXWav2Vec2BertDropout``
- ``NFKMLXWav2Vec2BertTrainable``
- ``NFKMLXWav2Vec2BertProcessor``
- ``NFKMLXQwen3TTSTrainingExample``
- ``NFKMLXTimesFMNet``
- ``NFKMLXTimesFMObjective``
- ``NFKMLXStableAudioTrainingNet``
- ``NFKMLXStableAudioTrainable``
- ``NFKMLXStableAudioObjective``
- ``NFKMLXStableAudioExample``
- ``NFKMLXTimesFMTrainable``
- ``NFKMLXVGG16Features``
- ``NFKMLXCLIPNet``
- ``NFKMLXCLIPProbe``
- ``NFKMLXCLIPProbeBackend``
- ``NFKMLXEmbeddingProbe``
- ``NFKMLXEmbeddingProbeBackend``
- ``NFKMLXEmbeddingAdapter``
- ``NFKMLXQwen3VLEmbeddingObjective``
- ``NFKMLXQwen3VLRerankerHead``
- ``NFKMLXQwen3VLRerankerObjective``
- ``NFKMLXEmbeddingRankingObjective``
- ``NFKMLXGTCRNObjective``
- ``NFKMLXNUWave2Objective``
- ``NFKMLXNUWave2Net``
- ``NFKMLXAllInOneTargets``
- ``NFKMLXAllInOneNet``
- ``NFKMLXAllInOneObjective``
- ``NFKMLXBasicPitchObjective``
- ``NFKMLXBasicPitchExample``
- ``NFKMLXBasicPitchNormalization``
- ``NFKMLXBasicPitchNet``
- ``NFKMLXConvTasNetNet``
- ``NFKMLXConvTasNetObjective``
- ``NFKMLXVADNet``
- ``NFKMLXVADObjective``
- ``NFKMLXVADSpecAugment``
- ``NFKMLXSileroVADNet``
- ``NFKMLXSileroVADObjective``
- ``NFKMLXSileroVADTrainable``
- ``NFKMLXAudioTaggerNet``
- ``NFKMLXAudioTaggerObjective``
- ``NFKMLXAudioTaggerSpecAugment``
- ``NFKMLXAudioTaggerTrainable``
- ``NFKMLXYOLONet``
- ``NFKMLXYOLOGenerationNet``
- ``NFKMLXYOLOBox``
- ``NFKMLXYOLOObjective``
- ``NFKMLXRetinaFaceNet``
- ``NFKMLXRetinaFaceAnnotation``
- ``NFKMLXRetinaFaceObjective``
- ``NFKMLXDepthAnythingNet``
- ``NFKMLXDepthSiLogObjective``
- ``NFKMLXColorizerNet``
- ``NFKMLXColorizerObjective``
- ``NFKMLXSiggraphNet``
- ``NFKMLXSiggraphColorizerObjective``
- ``NFKMLXRIFEv4Net``
- ``NFKMLXRIFEv4Objective``
- ``NFKMLXVGG19Features``
- ``NFKMLXYOLOEndToEndObjective``
- ``NFKMLXYOLOTrainable``
- ``NFKMLXRTDetrObjective``
- ``NFKMLXRTDetrPredictions``
- ``NFKMLXRTDetrTarget``
- ``NFKMLXRTDetrDenoisingGroup``
- ``NFKMLXRTDetrTrainingOutputs``
- ``NFKMLXRTDetrTrainable``
- ``NFKMLXWhisperNet``
- ``NFKMLXWhisperObjective``
- ``NFKMLXSeq2SeqNet``
- ``NFKMLXSeq2SeqDropout``
- ``NFKMLXT5Seq2SeqNet``
- ``NFKMLXTranslationObjective``
- ``NFKMLXTranslateGemmaObjective``
- ``NFKMLXLayaNet``
- ``NFKMLXLayaObjective``
- ``NFKMLXLayaTrainable``
- ``NFKMLXLayaExample``
- ``NFKMLXLayaEpisode``
- ``NFKMLXDeBERTaV2Net``
- ``NFKMLXDeBERTaV2Dropout``
- ``NFKMLXOpenJevDeBERTaNet``
- ``NFKMLXOpenJevDeBERTaObjective``
- ``NFKMLXOpenJevDeBERTaTrainable``
- ``NFKMLXOpenJevDeBERTaExample``
- ``NFKMLXOpenJevNet``
- ``NFKMLXOpenJevObjective``
- ``NFKMLXOpenJevExample``
- ``NFKMLXPplxDeciderNet``
- ``NFKMLXPplxDeciderObjective``
- ``NFKMLXPplxDeciderExample``
- ``NFKMLXPplxDeciderAdapter``
- ``NFKMLXGraniteHybridNet``
- ``NFKMLXGraniteObjective``
- ``NFKMLXNemotronHNet``
- ``NFKMLXNemotronObjective``
- ``NFKMLXLanguageNet``
- ``NFKMLXHybridLanguageNet``
- ``NFKMLXGemma3Net``
- ``NFKMLXCausalLanguageObjective``
- ``NFKMLXEagle3Draft``
- ``NFKMLXEagle3Objective``
- ``NFKMLXPEagleObjective``
- ``NFKMLXEagle3Trainable``
- ``NFKMLXMuon``
- ``NFKMLXDemucsNet``
- ``NFKMLXDenoiserObjective``
- ``NFKMLXDenoiserAugmentation``
- ``NFKMLXNAFNetNet``
- ``NFKMLXNAFNetObjective``
- ``NFKMLXNAFNetAugmentation``
- ``NFKMLXNAFNetTrainingRecipe``
- ``NFKMLXStyleTransferNet``
- ``NFKMLXStyleTransferObjective``
- ``NFKMLXAdaINNet``
- ``NFKMLXAdaINEncoder``
- ``NFKMLXAdaINDecoder``
- ``NFKMLXAdaINObjective``
- ``NFKMLXAdaINAugmentation``
- ``NFKMLXDemucsObjective``
- ``NFKMLXDemucsAugmentation``
- ``NFKMLXHTDemucsNet``
- ``NFKMLXHTDemucsTrainingRecipe``
- ``NFKMLXFRCRNNet``
- ``NFKMLXFRCRNObjective``
- ``NFKMLXMossFormer2Objective``
- ``NFKMLXTrellisTraining``
- ``NFKMLXTrellisObjective``
- ``NFKMLXTrellisTrainable``
- ``NFKMLXTrellisStructureExample``
- ``NFKMLXTrellisLatentExample``
- ``NFKMLXTrellisStructureEncoder``
- ``NFKMLXHi3DGenPipeline``
- ``NFKMLXTripoSGTraining``
- ``NFKMLXTripoSGObjective``
- ``NFKMLXTripoSGTrainable``
- ``NFKMLXTripoSGTrainingExample``
- ``NFKMLXTripoSGSurfaceEncoder``
- ``NFKMLXTripoSGLatentDraw``
- ``NFKMLXTripoSGAdapter``
- ``NFKMLXTripoSGFineTuning``
- ``NFKMLXTripoSGFineTuneOptions``

### Chat templates

- ``NFKMLXChatTemplateRenderer``
- ``NFKMLXChatTemplate``

### Weights & formats

- ``NFKMLXTorchCheckpoint``
- ``NFKMLXGGUF``
- ``NFKMLXGGUFTensorInfo``
- ``NFKMLXWeightPrecision``
- ``NFKMLXWeights``
- ``NFKMLXQuantization``

### Runtime

- ``NFKMLXResidency``
- ``NFKMLXExpertStore``
- ``NFKMLXRandom``
- ``NFKMLXGPU``
- ``NFKMLXDevice``
- ``NFKMLXError``
- ``NFKMLXDeviceType``
