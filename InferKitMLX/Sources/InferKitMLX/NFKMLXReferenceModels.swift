//
//  NFKMLXReferenceModels.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX

/// Reference MLX models registered with `NFKMLXModelRegistry`, so an Objective-C consumer can build
/// and run a local MLX model by name. These are the pattern a learned model follows: a keyer such as
/// CorridorKey's GreenFormer registers the same way, loading its weights from the URL and running its
/// network in the forward.
@objc(NFKMLXReferenceModels)
public final class NFKMLXReferenceModels: NSObject {

    /// Registers every model InferKitMLX ships in one call: the reference stand-ins (`green-screen-keyer`,
    /// `tone-speech`, and the `diffusion-*` oracle pipelines) and the real models (`real-esrgan-x4`,
    /// `depth-anything-v2-small`, `lama-inpaint`, `sd-inpaint`), with the names the model catalog's entries
    /// register for models that have only a factory. The families that read load options register last,
    /// replacing those names' factories with ones that read them, and the MLX engine's builder is registered
    /// with `NFKModelCatalog`. Call once at launch, then build any of them by name through
    /// `NFKMLXModelRegistry`, or by identifier through `NFKModelCatalog`.
    @objc public static func registerAll() {
        registerGreenScreenKeyer()
        registerToneSpeech()
        NFKMLXWhisper.register()
        NFKMLXParakeet.register()
        NFKMLXNemotronASR.register()
        NFKMLXCanary.register()
        NFKMLXVoxtral.register()
        NFKMLXGraniteSpeech.register()
        NFKMLXQwen3TTS.register()
        NFKMLXPhi4MM.register()
        NFKMLXMamba.register()
        NFKMLXGraniteHybrid.register()
        NFKMLXNemotronH.register()
        NFKMLXQwen4Exp.register()
        NFKMLXHybridLanguage.register()
        NFKMLXMarian.register()
        NFKMLXM2M100.register()
        NFKMLXNLLB.register()
        NFKMLXMADLAD.register()
        NFKMLXTranslateGemma.register()
        NFKMLXSeedX.register()
        NFKMLXHYMT.register()
        NFKMLXTranslationProvider.register()
        NFKMLXDemucs.register()
        NFKMLXHTDemucs.register()
        registerDiffusionUpscaler()
        registerDiffusionDepth()
        registerDiffusionInpainter()
        registerControlNet()
        NFKMLXRealESRGAN.register()
        NFKMLXDepthAnything.register()
        NFKMLXTripoSR.register()
        NFKMLXStableFast3D.register()
        NFKMLXSPAR3D.register()
        NFKMLXTrellisFactory.register()
        NFKMLXHi3DGenFactory.register()
        NFKMLXTripoSGFactory.register()
        NFKMLXMIDI3DFactory.register()
        NFKMLXDepthAnything3.register()
        NFKMLXU2Net.register()
        NFKMLXISNet.register()
        NFKMLXNAFNet.register()
        NFKMLXSAM.register()
        NFKMLXSAM2.register()
        NFKMLXSAM2.registerVideo()
        NFKMLXRIFE.register()
        NFKMLXRIFE.registerClip()
        NFKMLXRIFEv4.register()
        NFKMLXRIFEv4.registerClip()
        NFKMLXRAFT.register()
        NFKMLXLaMa.register()
        NFKMLXStableDiffusionInpaint.register()
        NFKMLXMarigold.register()
        NFKMLXStableNormal.register()
        NFKMLXSDUpscaler.register()
        NFKMLXStyleTransfer.register()
        NFKMLXAdaIN.register()
        NFKMLXCLIP.register()
        NFKMLXRVM.register()
        NFKMLXRVM.registerClip()
        NFKMLXCodeFormer.register()
        NFKMLXZeroDCE.register()
        NFKMLXZeroDCEPlus.register()
        NFKMLXMODNet.register()
        NFKMLXYOLO.register()
        NFKMLXYOLOGenerations.register()
        NFKMLXRTDetr.register()
        NFKMLXRFDetr.register()
        NFKMLXRFDetrSegmentation.register()
        NFKMLXBiRefNet.register()
        NFKMLXRetinaFace.register()
        NFKMLXSegFormer.register()
        NFKMLXSwinIR.register()
        NFKMLXHAT.register()
        NFKMLXColorizer.register()
        NFKMLXSiggraphColorizer.register()
        NFKMLXPose.register()
        NFKMLXVitPose.register()
        NFKMLXDDColor.register()
        NFKMLXDeepLab.register()
        NFKMLXConvTasNet.register()
        NFKMLXDenoiser.register()
        NFKMLXVAD.register()
        NFKMLXSileroVAD.register()
        NFKMLXDAC.register()
        NFKMLXSNAC.register()
        NFKMLXBigVGANFactory.register()
        NFKMLXMimi.register()
        NFKMLXMPSENetFactory.register()
        NFKMLXGTCRNFactory.register()
        NFKMLXMetricGANPlus.register()
        NFKMLXCMGAN.register()
        NFKMLXFRCRN.register()
        NFKMLXMossFormer2SRFactory.register()
        NFKMLXNUWave2.register()
        NFKMLXApollo.register()
        NFKMLXSGMSE.register()
        NFKMLXStoRM.register()
        NFKMLXMossFormer2Factory.register()
        NFKMLXDeepFilterNetFactory.register()
        NFKMLXVoiceRestoreFactory.register()
        NFKMLXResembleEnhanceFactory.register()
        NFKMLXSigLIP2.register()
        NFKMLXTAESD.register()
        NFKMLXAudioTagger.register()
        NFKMLXBiSeNet.register()
        NFKMLXBiSeNetV2.register()
        NFKMLXVideoSR.register()
        NFKMLXVideoSR.registerClip()
        NFKMLXCosmosTokenizer.register()
        NFKMLXMusic3.register()
        NFKMLXStableAudioGenerator.register()
        NFKMLXBasicPitch.register()
        NFKMLXAllInOne.register()
        NFKMLXMuScriptor.register()
        NFKMLXHFTTransformer.register()
        NFKMLXLTXVideoGenerator.register()
        NFKMLXLTX2Generator.register()
        NFKMLXWanVideoGenerator.register()
        NFKMLXWanAnimateGenerator.register()
        NFKMLXWanFunGenerator.register()
        NFKMLXWanS2VGenerator.register()
        NFKMLXWanDancerGenerator.register()
        NFKMLXSkyReelsV2Generator.register()
        NFKMLXSelfForcingGenerator.register()
        NFKMLXKreaRealtimeGenerator.register()
        NFKMLXSkyReelsV3ReferenceGenerator.register()
        NFKMLXSkyReelsV3ExtensionGenerator.register()
        NFKMLXSkyReelsV3AvatarGenerator.register()
        NFKMLXZImageGenerator.register()
        NFKMLXQwenImageGenerator.register()
        NFKMLXSD3Generator.register()
        NFKMLXFlux.register()
        NFKMLXFlux2.register()
        NFKMLXFlux3.register()
        NFKMLXBagel.register()
        NFKMLXSmolVLM.register()
        NFKMLXQwen3VL.register()
        NFKMLXPixtral.register()
        NFKMLXModernBERTReranker.register()
        NFKMLXQwen3VLReranker.register()
        NFKMLXChronos.register()
        NFKMLXTimesFM.register()
        NFKMLXSANAGenerator.register()
        NFKMLXSAM3.register()
        NFKMLXGroundingDINO.register()
        NFKMLXGroundedSegmentation.register()
        NFKMLXFluxControlNetGenerator.register()
        NFKMLXSD3ControlNetGenerator.register()
        NFKMLXFastSpeech2.register()
        NFKMLXCLIP.registerProbe()
        NFKMLXGemmaLanguage.registerMultimodal()
        NFKMLXCatalogImage.registerAdditionalModels()
        NFKMLXCatalogVideo.registerAdditionalModels()
        NFKMLXCatalogLanguage.registerAdditionalModels()
        NFKMLXCatalogAudio.registerAdditionalModels()
        NFKMLXOptionRegistrations.register()
    }

    /// Registers a simple text-to-speech synthesizer under `"tone-speech"`. The synth turns each
    /// character into a short tone whose pitch follows the character, a working stand-in for a learned
    /// TTS model and a reference for wiring `NFKMLXSpeechBackend` (text in, an audio file out).
    @objc public static func registerToneSpeech() {
        NFKMLXModelRegistry.register(name: "tone-speech") { _ in
            NFKMLXSpeechBackend(identifier: "tone-speech") { text, sampleRate in
                let samplesPerCharacter = sampleRate / 10          // 0.1 s per character
                var samples = [Float]()
                samples.reserveCapacity(max(text.unicodeScalars.count, 1) * samplesPerCharacter)
                for scalar in text.unicodeScalars {
                    let frequency = 120.0 + Double(scalar.value % 800)
                    for n in 0 ..< samplesPerCharacter {
                        let time = Double(n) / Double(sampleRate)
                        samples.append(Float(sin(2 * .pi * frequency * time)) * 0.3)
                    }
                }
                if samples.isEmpty { samples = [0] }
                return samples.withUnsafeBufferPointer { MLXArray($0, [samples.count]) }
            }
        }
    }

    /// Registers a simple green-screen keyer under `"green-screen-keyer"`. The forward keeps the plate
    /// as the straight foreground and derives an alpha matte from how strongly green dominates each
    /// pixel — a working stand-in for a learned keyer, and a reference for the registration pattern.
    @objc public static func registerGreenScreenKeyer() {
        NFKMLXModelRegistry.register(name: "green-screen-keyer") { _ in
            var configuration = NFKMattingConfiguration()
            configuration.emitsMatte = true
            configuration.readsHint = false
            return NFKMLXMattingBackend(identifier: "green-screen-keyer", configuration: configuration) { plate, _ in
                let channels = split(plate, parts: 3, axis: 2)          // [R, G, B], each [H, W, 1]
                let greenness = channels[1] - maximum(channels[0], channels[2])
                let alpha = clip(1.0 - greenness * 4.0, min: 0.0, max: 1.0)   // strong green -> low alpha
                return concatenated([plate, alpha], axis: 2)            // [H, W, 4]: straight fg + matte
            }
        }
    }
}
