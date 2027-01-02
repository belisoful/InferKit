<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: text-to-speech

- `NFKMLXChatterbox` / `NFKMLXChatterboxTTS` (`@objc` factory) — **Chatterbox** (Resemble AI, MIT), zero-shot
  VOICE-CLONING text-to-speech, the third TTS beside FastSpeech2 and Kokoro and the first that takes a
  reference voice. Five networks, ported stage by stage with a parity record gating each
  (`run_reference.py chatterbox_voice` / `chatterbox_t3` / `chatterbox_s3gen`, the `chatterbox` oracle env,
  `IK_VAL_CHATTERBOX` = the release directory), all on the released weights and the validation clip:
  - **VoiceEncoder** (`NFKMLXChatterboxVoiceEncoderNet`, `ve.safetensors`): a 40-band unscaled power mel
    (no log; librosa Slaney to 8 kHz, every STFT frame kept) over the librosa-trimmed 16 kHz prompt
    (20 dB below the loudest 2048-sample frame, ported exactly), cut into 160-frame partials at step 77
    (`round((16000 / 1.3) / 160)`), a 3-layer LSTM → linear → ReLU → L2 per partial, mean → L2. Trim
    exact, mel 0.99999999999984, partials 0.999999999999, embedding 0.9999999999995.
  - **S3 speech tokenizer** (`NFKMLXS3TokenizerNet`, the `tokenizer.` subtree of `s3gen.safetensors`):
    Whisper's 128-band log-mel exactly (`NFKMLXMel.logMel` is reused), two stride-2 GELU convolutions
    (100 Hz → 25 Hz), six FSMN-attention blocks at 1280 over 20 heads (a depthwise 31-tap memory over
    the values added to the attention output; rotate-half rotary at 64, base 10000; the reference's
    `headDim^-0.25` on q and k is one `1/√headDim`), and an 8-channel base-3 FSQ (`round(tanh · 0.999) + 1`
    read as a base-3 number, 6561 codes). Mel 0.99999999998, states 0.9999999999, codes **87/87 exact** on
    both the six-second crop and the whole prompt.
  - **T3** (`NFKMLXT3Net`, `t3_cfg.safetensors`): the shipped dense decoder `NFKMLXLanguageNet` as a
    Llama 520M (30 layers, 16 heads × 64, no q/k norm, theta 500000) under **llama3 rope scaling**, which
    `NFKMLXRoPEScaling` now implements (factor 8, low/high frequency factors 1/4 over the 8192 window; at
    parity with transformers' `ROPE_INIT_FUNCTIONS` on two configurations, worst relative difference
    < 1e-5, added to the rope record). Conditioning is a 34-token prefix: `spkr_enc(speaker)`, a
    **Perceiver** (32 learned queries cross-attend to the prompt codes' `speech_emb + speech_pos_emb`, then
    self-attend once; 4 heads, one shared LayerNorm) and `emotion_adv_fc(exaggeration)`; then the text
    with learned positions and the start-of-speech token. Three reference quirks are reproduced, not
    fixed: `inference` feeds the start-of-speech embedding twice at speech position 0; the CFG
    unconditional row zeroes the text embedding but keeps the text positions; and generated code `i`
    takes speech position `i + 1`. The text tokenizer (`NFKMLXChatterboxTextTokenizer`) reads
    `tokenizer.json` directly — a plain character BPE with a `Whitespace` pre-tokenizer and literal added
    tokens, spaces replaced by `[SPACE]` first, plus `punc_norm` — token-exact against `tokenizers`.
    Sampling is the reference's chain (CFG 0.5 → repetition penalty 1.2 over every generated id → temperature
    0.8 → min-p 0.05 → top-p; `NFKMLXT3Sampler.processed`), pinned against transformers' own processors on
    the first step to 2e-5; temperature 0 is this port's greedy addition. Teacher-forced over the
    reference's own sampled sequence: cond 0.9999999999997, embeds 0.9999999999997, logits
    0.99999999999943 / 0.9999999999992 (both CFG rows), **argmax 79/79**. HF `hidden_states[-1]` Is the
    post-norm state (verified empirically on transformers 5.2, since T3 reads it as the head input).
  - **S3Gen token-to-mel** (`NFKMLXS3GenNet.flow`): the **CAMPPlus x-vector** over a ported Kaldi fbank
    (25/10 ms, 512-point, DC removed per frame, pre-emphasis 0.97 with replicate padding, the POVEY window
    `hann^0.85`, HTK mel 20 Hz–Nyquist, `log(max(x, ε))`, then the utterance mean removed) — an FCM 2-D
    head over the (frequency, time) plane whose stride hits frequency only, three CAM-dense TDNN blocks
    (12/24/16 layers, growth 32, a sigmoid gate from the utterance mean plus a 100-frame segment mean),
    statistics pooling (unbiased std), a 192-wide affine-free BatchNorm embedding; fbank 0.99999999995,
    x-vector 0.999999999999. The 24 kHz prompt mel (Matcha's: 1920/480, reflect pad 720, `sqrt(power +
    1e-9)`, log-clamp 1e-5) 0.9999999998. The **UpsampleConformerEncoder** (espnet `rel_pos` positions
    `T-1 … -(T-1)` with `√d` input scale, a 3-frame pre-lookahead convolution, six pre-norm rel-pos layers
    at epsilon 1e-12 with the appendix-B shift, nearest ×2 + left-padded 5-tap conv, four more layers, a
    final norm) 0.9999999999997; `mu` 0.9999999999998. The **CausalConditionalCFM**: ten Euler steps on
    `1 − cos(t·π/2)`, the estimator run as a batch of two (the unconditional row with zero mu, speaker, and
    prompt mel), `(1 + 0.7)·cond − 0.7·uncond`; the **ConditionalDecoder** (input `[x, mu, speaker, cond]` =
    320 channels; one down stage, twelve mid, one up, each a causal resnet block — left-padded 3-tap convs,
    LayerNorm over channels, Mish, the timestep MLP added between — plus four diffusers
    `BasicTransformerBlock`s with plain LayerNorms and a GELU FF; the released single level makes both
    resamples a causal 3-tap conv). First-step velocity 0.9999999999997, the solved mel 0.9999999999999.
  - **HiFT vocoder** (`NFKHiFTGeneratorNet`, `mel2wav.`): ConvRNNF0Predictor (five ELU convs, `|linear|`)
    0.99999999999997; the NSF harmonic source (nine harmonics, `2π·(cumsum(f0·k/sr) mod 1)`, voiced above
    **10 Hz**, `tanh(linear)`) **cosine 1.0** with the random phases and noise zeroed (the oracle zeroes
    them; the consumer path draws them); the generator — three transposed-conv upsamples (×8, ×5, ×3), the
    source's own 16-point STFT injected at each scale through strided convolutions, Snake residual blocks, a
    One-sample reflection pad before the last scale, the one bare `leaky_relu` at 0.01 before `conv_post`
    (the HiFi-GAN/Kokoro trap again), `exp` magnitude clipped at 100, `sin` phase, iSTFT at 16/4 through the
    shared `NFKKokoroSTFT` — waveform 0.99999999999, with the reference's 40 ms leading fade.
  End to end on the released weights: the validation clip as the voice, "The quick brown fox jumps
  over the lazy dog." → 3.38 s of 24 kHz speech that the package's own Parakeet (at parity) transcribes
  back exactly (`testChatterboxSynthesizesSpeechParakeetTranscribes`), and the release's built-in voice
  (`conds.pt`, read through the native torch reader: nested dicts flatten to `t3.` / `gen.` keys)
  speaks through the backend. `NFKMLXChatterboxTTS(directoryURL:)` loads all five; `conditionals(voice:
  sampleRate:)` is `prepare_conditionals` (resample to 24 kHz then to 16 kHz through
  `NFKMLXAudioRate.matched` — the reference's librosa/torchaudio resamplers are not bitwise, so the
  parity records take the recorded waveforms at each rate as inputs and the consumer path is a documented
  resampler approximation); `@objc chatterboxBackendWithDirectoryURL:voiceURL:error:` returns an
  `NFKMLXSpeechBackend` (24 kHz WAV under `NFKOutputAudio`; nil voice = `conds.pt`). A request's WAV
  clip under `NFKInputVoiceReference` (an `NFKAudioAsset` or its data) replaces the build's voice for
  that request (2026-10-27), so the catalog's `chatterbox`, built in `conds.pt`, clones any voice. The
  backend keeps the last clip's conditionals and compares the clip's bytes, so a run of requests in one
  voice prepares it once. `NFKMLXSpeechBackend` takes `inputKeys:` for this and declares them.
  `testChatterboxClonesTheVoiceARequestCarries` measures the request path against the `voiceURL` factory
  under one seed: equal to 1e-4. **Two oracle
  traps**: `solve_euler` calls `estimator.forward` Directly, so a forward hook never fires (wrap the
  method); and the prompt mel's frame count can be odd (173) while the codes are trimmed to `mel // 2`
  (86), so the generated mel is `2n − 1` frames rather than `2n`. Weights: `ResembleAI/chatterbox`
  (`ve.safetensors` 7 MB, `t3_cfg.safetensors` 2.1 GB, `s3gen.safetensors` 1.1 GB, `tokenizer.json`,
  `conds.pt`). pyannote diarization stays blocked (gated `pyannote/segmentation-3.0`, no token here).
  **The MULTILINGUAL release (2026-06-10) is an in-place update to the same repository**, not a new
  one, which is why no `Chatterbox-Multilingual` repository exists to find. It adds
  `t3_mtl23ls_v3.safetensors` (2.1 GB), `s3gen_v3.safetensors` (1.1 GB) and
  `grapheme_mtl_merged_expanded_v1.json` beside the English files, and
  `NFKMLXChatterboxTTS(directoryURL:)` prefers each of the three when the directory carries it. The
  two T3 checkpoints hold the SAME 292 tensors and differ only in the text embedding's width, 704
  against 2454, so `NFKMLXChatterbox.makeT3(from:)` reads the width from the checkpoint rather than a
  constant; `s3gen_v3` drops the one `tokenizer._mel_filters` buffer, which this package computes.
  **The tokenizer is the grapheme file, and `mtl_tokenizer.json` in the same repository is NOT it**:
  the grapheme file holds 2454 entries, exactly the text embedding's width, where `mtl_tokenizer.json`
  stops at 2352 and pads with placeholders where the grapheme file gives real characters. Both
  synthesize English identically, because the divergence is in ids the Latin text never reaches, so
  only holding the tokenizer's width against the checkpoint's catches the wrong pairing.
  The text layer (`encode(_:language:)`, `NFKMLXChatterboxMultilingual.swift`) follows the reference's
  order: lowercase, NFKD, the language's own rewriting, the bracketed `[xx]` tag, then the byte-pair
  encoder. **Chinese Cangjie encoding and Korean Jamo decomposition are ported**; the reference reaches
  for an optional package for Japanese (`pykakasi`), Chinese word segmentation (`spacy_pkuseg`), Hebrew
  (`dicta_onnx`) and Russian (`russian_text_stresser`) and passes the text through unchanged when one
  is absent, which is the path this implements for all four. A reference with pykakasi or pkuseg
  installed therefore produces DIFFERENT text for ja and zh, so the parity record is taken with those
  two disabled; full fidelity there wants a kanji-to-hiragana converter and a word segmenter.
  One reference detail was load-bearing and had been missing from the English path too: `punc_norm`'s
  sentence enders include the CJK marks, so a line already closed by one of them takes no second Latin
  full stop. Without it, ja and zh each gained one trailing token.
  Language ids: `NFKMLXChatterbox.supportedLanguages`, the 23 the reference lists.
  **The backend reads the language (2026-12-08).** `NFKMLXChatterbox.speechBackend(directoryURL:…)` builds the
  multilingual model when the directory holds its files (`NFKMLXChatterboxTTS.isMultilingual`, the T3 text
  embedding at 2454, which is how the reference tells them apart) and then reads
  `NFKMLXChatterboxParameterKey.language` (`NFKMLXParameterChatterboxLanguage`), English when absent, and
  passes it to `synthesize(text:conditionals:t3Options:language:)`, so the text takes the multilingual path
  and its `[xx]` tag. The English release declares no language key and refuses any language but `en`.
  The catalog's `chatterbox` entry lists the English files only, so its options carry no language. Not
  ported from the multilingual reference: the installed package's `repetition_penalty` of 2.0 (upstream
  1.2), its alignment-stream analyzer, and upstream's trim of the last token's audio. Tests:
  `NFKMLXChatterboxParameterKeyTests.testTheLanguageKeyTagsTheTextOfAMultilingualBuild`,
  `testALanguageTagOpensTheMultilingualText`.
  Customization of the original Chatterbox's T3: `NFKMLXChatterbox.fineTuneT3` (`NFKMLXChatterboxTraining.swift`), LoRA on the
  decoder's attention, saved merged as a release directory. Resemble AI publishes no training script.
  - The objective scores each next speech code. `T3.loss` at resemble-ai/chatterbox ab55923c scores each code against itself,
    over the wrong axis; `run_reference.py chatterbox_loss` (`IK_PARITY_CHATTERBOX_LOSS`, `chatterbox` env) records both.
  - The Perceiver's key bias has a gradient of zero in theory, so its rounding is held to the reference's.
  - Twelve steps at 1e-3 on one 3.5 s recording lower the released English T3's loss on it from 4.51 to 0.31, at a peak of
    4.1 GB, and the saved directory reloads through the factory at the same loss.
- `NFKMLXQwen3TTS` / `NFKMLXQwen3TTSNet` (`@objc` factories) — **Qwen3-TTS 12 Hz** (Alibaba Qwen, Apache-2.0),
  ten-language speech synthesis at 24 kHz in five releases, ported from QwenLM/Qwen3-TTS at `022e286b`
  (`IK_QWEN3TTS_SRC`; releases `IK_VAL_QWEN3TTS_06B_BASE`, `_06B_CUSTOM`, `_17B_BASE`, `_17B_CUSTOM`,
  `_17B_DESIGN`):
  - **Talker** (`NFKMLXQwen3TTSTalker`): a Qwen3 decoder with QK-norm over the sum of a text row
    (`text_projection`, `fc2(silu(fc1))`, from the 151936-row text embedding) and a codec row (3072 codes).
    Its multimodal rotary positions are interleaved with all three rows equal, which is one 1-D rotary, so
    the reader reads no sections and refuses a non-default `rope_type`. `codec_head` scores each frame's
    first code.
  - **Code predictor** (`NFKMLXQwen3TTSCodePredictor`): five Qwen3 layers. Per frame it runs a fresh cache
    over the talker's emitting hidden state and the first code's embedding, then writes codes 1 to 15,
    each from its own head and fed back through its own talker-width embedding.
    `small_to_mtp_projection` exists where the widths differ (1.7B); at 0.6B it is the identity and the
    release has no key for it.
  - **Speaker encoder** (`NFKMLXQwen3TTSSpeakerEncoder`, Base only): ECAPA-TDNN with reflect "same"
    padding and no BatchNorm, over a 128-band Slaney mel at 24 kHz (n_fft 1024, hop 256, periodic Hann,
    reflect pad 384, `log(clamp(sqrt(power + 1e-9), 1e-5))`). The release numbers its first block
    `blocks.0`; `sanitized` renames it `input_block` and shifts the rest down.
  - **Speech tokenizer** (`NFKMLXQwen3TTSCodec`, `speech_tokenizer/`): a Mimi encoder with full causal
    attention (the stated 250-frame window is never applied by the reference) whose output trims to
    `ceil(N / 1920)` frames, and a decoder read from `decoder_config`, decoded in chunks of 300 frames
    with 25 frames of left context as the reference does.
  - **Prompt and generation** follow `modeling_qwen3_tts.py` line by line: the role ids, the think or
    no-think codec prefix with the language row, the speaker row (an x-vector, a CustomVoice speaker, or
    none), `tts_pad` × n + `tts_bos` over the codec prefix, streaming and non-streaming text, the ICL
    layouts, a prepended instruction, and the dialect override where the language is Chinese or auto.
    The sampler applies transformers' processor order: repetition penalty over generated first codes, a
    two-frame minimum, the top 1024 codes suppressed except end-of-speech, then temperature, top-k, top-p.
    The wrapper's rules hold: 0.6B CustomVoice drops the instruction, a Base clone takes none, and an ICL
    decode prepends the reference codes and cuts their share of samples.
  - **Backend**: `NFKInputPrompt` in, a 24 kHz WAV out, resampled to the rate `NFKParameterSampleRate` names
    (`hasFixedRate`). Base reads `NFKInputVoiceReference` and
    `NFKMLXQwen3TTSParameterKey.referenceTranscript` (with it, in-context cloning; without, the x-vector
    alone), caches the last cloned voice, and resamples the clip with the torchaudio sinc resampler where
    the reference uses librosa's soxr. CustomVoice reads `NFKParameterVoice`; VoiceDesign and 1.7B
    CustomVoice read `NFKMLXQwen3TTSParameterKey.instruction`. A backend declares the keys its own release
    reads (`requestParameterKeys(for:)`, `requestInputKeys(for:)`), and its catalog entry lists the same ones. A
    CustomVoice request without a speaker takes `vivian`, or a fine-tuned release's first speaker. Factories: `backendWithDirectoryURL:error:`,
    `…precision:error:`, `backendWithRelease:revision:cacheDirectoryURL:precision:error:` and its
    `completionHandler:` peer (a nil revision fetches the measured commit), `register()` for the five names.
  - **Parity** (`NFKMLXQwen3TTSTests`), worst over each seam's cases, floored:
    - Tiny Base (`run_reference.py qwen3tts`, `IK_PARITY_QWEN3TTS_TINY`; the voice, x-vector, in-context,
      padded in-context, and non-streaming in-context prompts, greedy and seeded sampled): speaker mel
      0.999999999999816, x-vector 0.999999999999881, prefill rows 0.999999999999996, trailing rows
      0.999999999999998, greedy talker logits 0.999999999999901, sampled talker logits 0.999999999999895,
      sampled code predictor logits 0.999999999999868; greedy codes exact in every prompt. Controls: another
      speaker without a dialect 0.956841, the streaming text left out 0.999735, the frames embedded with other
      residual codes 0.553542.
    - 12 Hz speech tokenizer on the released weights (`qwen3tts_codec`, `IK_PARITY_QWEN3TTS_CODEC`): codes of a
      2.5 s signal exact; decoder input convolution 0.999999999999808, transformer output 0.999999999999444,
      waveform 0.999999999964998, chunked waveform (16-frame chunks, 5 of context) 0.999999999986860.
    - Released 0.6B Base cloning the validation clip (`qwen3tts_release`, `IK_PARITY_QWEN3TTS_RELEASE_F32`),
      float32: x-vector 0.999999999996382, the reference clip's codes exact; in context, prefill rows
      0.999999999999910, trailing rows 0.999999999999971, greedy talker logits 0.999999999999443, sampled
      talker logits 0.999999999999382, sampled code predictor logits 0.999999999997919; x-vector only, prefill
      rows 0.999999999999973, trailing rows 0.999999999999607, greedy talker logits 0.999999999999422, sampled
      talker logits 0.999999999999409, sampled code predictor logits 0.999999999998004.
    - The same at bfloat16 (`NFKMLXBFloat16ParityTests`), against the reference at bfloat16 with the talker
      and code predictor on transformers' eager attention: every talker layer of the prefill and every code
      predictor layer of the first frame on the reference's input within 0.00013 of the floor (talker layer
      12). End to end, the x-vector 1.745e-06 from float32 against the reference's 1.924e-06, the talker's
      last state 9.565e-05 against 8.580e-05. The reference's default `sdpa` reaches torch's CPU flash
      kernel, which rounds the attention elsewhere; layer 1 builds a channel near 1128 that dominates every
      later layer's cosine, so a misplaced rounding reads in layers 0 and 1 alone. The speaker encoder rounds
      each convolution once with its bias, sums and averages over time in float32, and takes the pooling
      weight as `1 / round(T)` rounded, as torch does.
  - **Shared runtime.** Taken: the precision ladder (as published, float32) and runtime weight
    quantization of the talker and its code predictor. The speech tokenizer stays float32, as the release
    stores it and the reference runs it. Not taken, each with its reason: streamed residency, since a
    1.7B release is 4.5 GB and the talker cannot start before the whole prompt is prefilled, so the
    planner's resident load is the only form (the 8 GB tier refuses it); partial audio through the job,
    since `NFKMLXSpeechBackend` reports no partial result for any synthesizer (the codec's 300-frame
    chunks with 25 frames of left context would admit one once it does); key-value cache quantization and
    a draft model, since the talker's cache holds a few hundred frames and the code predictor's fresh
    17-position cache dominates each frame's cost.
  - **Universal runner**: `modelTypes` `qwen3_tts`, judged by `NFKMLXFamilyJudge.qwen3TTS`, which refuses
    another activation, a sliding window, a 25 Hz speech tokenizer, an encoder geometry the codec does not
    build, a Base release without a speaker encoder, and a text tokenizer without `vocab.json` and
    `merges.txt`. Each repository takes its own variant's template by `tts_model_type` and `tts_model_size`.
  - **Customization** (`full`, ships): `NFKMLXQwen3TTS.fineTune` is the reference's
    `finetuning/sft_12hz.py` speaker recipe (AdamW at 2e-5 with weight decay 0.01, four utterances an
    update, clipped at 1, the speaker encoder frozen) over the utterance layout of `finetuning/dataset.py`
    (`NFKMLXQwen3TTSTrainingExample`, built by `trainingExample(text:samples:speaker:)`).
    `NFKMLXQwen3TTSNet.fineTuneLoss` is the talker's cross-entropy on each frame's first code and the end
    marker plus 0.3 times the code predictor's on the other fifteen, paired as generation pairs them. The
    script at `022e286b` departs from that pairing in three places, recorded as the oracle's control: both
    losses pass labels already aligned to their logits through `loss_function`, which shifts them again;
    the code predictor reads the hidden state one position late; and the text embedding enters without
    `text_projection`, which fails outright at 0.6B, whose talker is narrower than the text embedding.
    Held to the reference's own modules by `run_reference.py qwen3tts_loss` (`IK_PARITY_QWEN3TTS_LOSS`):
    10.556902 against 10.556901, with the script's own arithmetic at 10.443962 as the control.
    `saveCustomVoice` writes the script's checkpoint: the base files, `config.json` marked `custom_voice`
    with the speaker at codec row 3000, and the talker with the x-vector in that row and no speaker
    encoder; it reloads through `network(directoryURL:)` and `backendWithDirectoryURL:error:`. The script
    trains under bfloat16 mixed precision; the recipe defaults to float32 and takes `precision:`.
- `NFKMLXPhonemizer` (protocol) + two paths for the TTS text→phoneme front-end. `NFKMLXEspeakPhonemizer`
  (macOS only) shells out to a **system-installed** espeak-ng — InferKit does not bundle it (GPLv3);
  `Tools/espeak/install.sh` installs it and the phonemizer uses it only when present (`isInstalled`).
  `NFKMLXNeuralG2P` is the in-toolkit path: a compact encoder-decoder transformer (reusing `NFKWhisperBlock`)
  mapping graphemes → phonemes, no external dependency, permissively licensed. Both conform to
  `NFKMLXPhonemizer`; the neural model has a `loadWeights` + round-trip test (grapheme/phoneme vocabs are
  load-time artifacts). These are the front-end for a full TTS chain (phonemes → acoustic → vocoder).
  The model is this package's own: it has no published checkpoint and no reference to measure against.
  `NFKMLXNeuralG2PTraining.swift` trains it on a lexicon in CMUdict's format with the cross-entropy of each phoneme under
  teacher forcing, over every parameter; torch's Adam at 1e-3, a warm-up over the first tenth of the run, a linear fall to
  zero, and a gradient norm of 1 are the package's own settings. The first two phoneme symbols are the start and end tokens,
  which `<blank>` and `<unk>` fill in the FastSpeech2 vocabulary. A lexicon holds single words, so `phonemes(for:)` reads a
  sentence one word at a time. `NFKWhisperBlock` takes an `audioMask` for words of different lengths in one batch.
  Tested without a reference: an even guess costs the logarithm of the vocabulary, a padded word reads as it does alone, and
  a small model learns its lexicon, reads a sentence made of its words, and reloads through the factory.
- `NFKMLXTTS` + `NFKMLXAcousticNet` + `NFKMLXHiFiGAN` — the complete text-to-speech voice.
  `NFKMLXAcousticNet` (FastSpeech2-style: phoneme embedding → transformer encoder → duration predictor
  → length regulator (gather-expand by rounded durations) → decoder → mel projection, reusing
  `NFKWhisperBlock`). `NFKMLXHiFiGANNet` is the vocoder (mel → waveform: `conv_pre` → transposed-conv
  upsampling via `NFKDemucsConvT1d` + multi-receptive-field dilated `NFKHiFiResBlock`s → `conv_post`/tanh).
  `NFKMLXTTS` chains a `NFKMLXPhonemizer` + acoustic + vocoder and exposes `makeSpeechBackend()`
  (text → WAV) via `NFKMLXSpeechBackend`. Acoustic/vocoder load safetensors separately; each has a
  round-trip test, and the full text→audio chain is tested end to end.
  The vocoder runs real released weights at reference parity: jik876's UNIVERSAL_V1 generator
  (whose geometry is this port's default configuration), cosine 0.9999999999341 against the
  reference's own `models.py` on a deterministic mel — a vocoder is a pure function of its mel, so
  nothing about speech needs assuming. The release stores every convolution weight-normalized
  (`weight_g`/`weight_v`); `Tools/hifigan-to-safetensors/convert.py` fuses `g·v/‖v‖`, which is the
  reference's own `remove_weight_norm`. Reaching parity found a real defect: the reference's one bare
  `F.leaky_relu(x)` before `conv_post` runs at PyTorch's default slope 0.01 where every other
  activation is 0.1 — with 0.1 the released weights score 0.99954, measured both ways. The
  upsampling stages load through the Demucs ConvT treatment (`[in, out, k]`, name-gated).
  The trained acoustic model is ported too, and the voice is complete. `NFKMLXFastSpeech2Net`
  is the espnet FastSpeech2 conformer (through the transformers layout, whose implementation is the
  oracle): relative-position attention with the Transformer-XL shifting trick, macaron post-norm
  conformer layers (`normalize_before: false`), a GLU convolution module with BatchNorm, conv-FFN
  blocks, duration/pitch/energy variance adaptors (pitch and energy predicted per phoneme and
  embedded before the durations stretch to frames), the length regulator, and the residual postnet.
  Reference parity on the released LJSpeech weights on the first numeric run: encoder
  0.9999999999998, durations exact frame for frame, pitch/energy/mel all ≥ 0.9999999999. Module keys
  are the checkpoint's names.
  `NFKMLXVoice` chains it with the vocoder and the release's own 78-symbol ARPAbet vocabulary (the
  matching phoneme table), exposed through `makeSpeechBackend(phonemize:)`. The vocoder must be the
  Paired release (`espnet/fastspeech2_conformer_with_hifigan`, `vocoder.` prefix, weight norm
  already fused): espnet's acoustic model emits mels normalized by its training statistics, and the
  universal jik876 generator — same geometry, raw-log-mel convention — turns them into loud garbage.
  Measured, not assumed: the end-to-end test synthesizes "hello world" and has the package's own
  Whisper (real weights, at parity) transcribe it — with the universal vocoder Whisper hears
  "(indistinct)", with the paired one **" hello, world."** — which closes the loop TTS → audio → ASR
  entirely inside this package on released weights.
  **The sequence ends with `<sos/eos>` (2026-12-08).** The release's transformers tokenizer
  (`FastSpeech2ConformerTokenizer._tokenize`) drops spaces and appends its eos token, id 77, after the last
  phoneme, and the acoustic model was trained on sequences closed that way. `NFKMLXVoice.speak` reads
  `sequenceIdentifiers(for:)`, which appends the vocabulary's `<sos/eos>` when the vocabulary holds it; a
  hand-chained vocabulary without it adds nothing. The parity test feeds the net its ids directly and is
  unchanged. Test: `NFKMLXVoiceBackendTests.testASpokenSequenceEndsWithTheEndOfSequenceId`.
  **A release directory alone builds (2026-12-08).** The release (`espnet/fastspeech2_conformer_with_hifigan`
  at `7c7b76cc`: `config.json`, `vocab.json`, `pytorch_model.bin`, the tokenizer configs) holds no
  phonemizer; its `FastSpeech2ConformerTokenizer` calls the separate `g2p_en` package and reads only
  `vocab.json` from the release, and the acoustic model reads phoneme ids alone. No `NFKMLXNeuralG2P`
  checkpoint is published. `NFKMLXFastSpeech2.voiceBackend(directoryURL:)` (`@objc voiceBackendWithDirectoryURL:error:`),
  which `register()` builds through, phonemizes text through `g2p.safetensors` when the directory holds
  one; otherwise `NFKMLXVoiceSymbols` reads the prompt as the vocabulary's symbols separated by white
  space (the special `<…>` entries excluded) and fails any other prompt with a message naming
  `g2p.safetensors` and `voiceBackendWithDirectoryURL:phonemizer:`. The registry used to require the file,
  so a catalog download alone did not build. Tests:
  `NFKMLXVoiceBackendTests.testAReleaseWithoutAG2PCheckpointSpeaksItsPhonemeSymbols`,
  `testAReleaseWithAG2PCheckpointPhonemizesText`.
  `NFKMLXFastSpeech2Training.swift` fine-tunes the acoustic model (`run_reference.py fastspeech2_loss`, `llm` env,
  `IK_ESPNET_SRC` = espnet/espnet f47519e, `--checkpoint` the release's directory, `IK_PARITY_FASTSPEECH2_LOSS`, float64).
  The record runs transformers' network on the released weights in training mode under ESPnet's `FastSpeech2Loss`, `NoamLR`,
  `LogMelFbank`, `Energy`, and `GlobalMVN`. The loss is the mean absolute error of the mel before and after the postnet, the
  squared error of `log(duration + 1)`, and the squared errors of the pitch and the energy, each a mean over the batch's own
  tokens or frames. The mel decodes from the recording's durations, pitch, and energy, and the pitch predictor's gradient stops
  at the encoder. The settings are `egs2/jvs/tts1/conf/tuning/finetune_fastspeech2.yaml`: Adam at 0.1 under Noam's schedule
  for a width of 384 and a warm-up of 4,000 updates, 8 batches an update, and a gradient norm of 1. A padded row still reaches
  the convolutions and the batch normalizations, as in the reference, so a batch of unequal recordings differs from the same
  recordings alone. The recipe needs three things the package does not make: durations from a forced aligner, a pitch track (the
  reference's is WORLD's DIO, 80 to 400 Hz), and the statistics the targets are normalized with. The transformers release drops
  those statistics. `espnet/kan-bayashi_ljspeech_conformer_fastspeech2` has them as `feats_stats.npz`, `pitch_stats.npz`, and
  `energy_stats.npz` under its Tacotron 2 teacher's `stats/train`, and `NFKMLXFastSpeech2Statistics` reads those archives. The
  paired vocoder reads mels in that normalization.
  Measured on the released weights over two padded utterances: mel 2.2926044, duration 1.146622, pitch 0.90494, and energy
  1.25907, each within 1e-6 of float64; every output at cosine 0.999999999998 or higher; the norm of every
  gradient within 0.0008%, and the lowest cosine 0.9999999997 among those of at most 100,000 values; 13 tensors after two of the recipe's updates at cosine 0.99998 or higher; the
  mel features within 1.4e-5. 20 steps on three synthesized recordings take the release's loss from 8.28 to 0.58.
  **The released postnet is dead.** All five of its batch normalizations scale by exactly zero, so nothing passes them and no
  gradient comes back. Fine-tuning the release leaves its convolutions and scales as they are, in ESPnet as here, and moves only
  the last normalization's bias there. The oracle replaces those five normalizations with recorded live ones (`p::`), which both
  tests load, so that the postnet's gradients are compared too.
- `NFKMLXKokoro` / `NFKMLXKokoroNet` (`@objc`) — **Kokoro-82M**, a StyleTTS2 / iSTFTNet text-to-speech
  voice (hexgrad, Apache-2.0), a second TTS beside FastSpeech2 and the most popular on-device one. The
  pipeline: a **PL-BERT (Albert)** phoneme encoder (12 parameter-shared layers over a factorized 128-wide
  embedding), a `bert_encoder` projection, a **duration predictor** (a DurationEncoder of bidirectional
  LSTM + AdaLayerNorm blocks that re-concatenates the style vector each layer, then an LSTM and a
  duration head), the **alignment** by the rounded durations, an **F0/energy predictor** (a shared LSTM
  then AdaIN residual blocks with a depthwise-ConvTranspose upsample), a separate **TextEncoder** (CNN +
  LSTM), and an **iSTFTNet decoder** — AdaIN residual blocks over the alignment-expanded encoding, then a
  generator with a **harmonic sine source** (`SourceModuleHnNSF`), upsampling transposed convolutions,
  Snake-activated `AdaINResBlock1`s, a noise band from the source's STFT, and an **inverse-STFT** head.
  Reference parity on the released weights, seam by seam against the vendored `KModel` (`run_reference.py
  kokoro`, `IK_PARITY_KOKORO` + `IK_VAL_KOKORO`, the `llm` env): the PL-BERT 0.99999999999, the projection
  0.99999999999, the DurationEncoder 0.99999999999, durations 0.99999999999, F0/energy 0.99999999999, the
  TextEncoder 0.99999999999, the asr 0.99999999999, and the decoder's encode and full decode stack exact
  (0.9999999999995 / 0.9999999999991 — every AdaIN residual block, the F0/N stride-2 convs, and the
  depthwise-ConvTranspose upsample). The vocoder is float-precision-limited, not a modeling gap: the
  reference multiplies the accumulated sine phase by the upsample scale (≈18000 radians — the NSF sine
  oscillates at F0 over the whole clip) before `sin`, and a float32 argument of that size holds ~two
  fractional digits, so a torch/MLX rounding difference bounds the sine source at 0.99999 and the waveform
  cosine near 0.996 — the same class as the Music3 e2e, so the deterministic seams are the ground and the
  audio is compared loosely. The full consumer path (`loadVocab` + `loadVoice` + `synthesize(phonemes:voice:)`,
  per-Unicode-scalar phoneme mapping) reproduces the reference waveform at 0.997.
  Three facts are load-bearing, all found by the parity run. The released `.pth` stores each top-level
  module's state_dict under a `module.` DataParallel prefix (`bert.module.embeddings…`) which KModel strips
  at load and the loader strips too. The sine source's voiced threshold is **10, not 0** — SourceModuleHnNSF
  passes `voiced_threshod=10` to SineGen. And the generator's one bare `leaky_relu` before `conv_post` runs
  at the default slope 0.01 where every other activation is 0.1 (the same HiFi-GAN trap). All the
  bidirectional LSTMs load through the shared PyTorch→MLX fold (`weight_ih_l0`/`hh` → `Wx`/`Wh`, biases
  summed, forward/reverse), the weight-norm convs fuse `g·v/‖v‖`, and the `AdaINResBlock1` Snake `alpha`
  ParameterLists stack into one parameter. The misaki phonemizer is not required (it pulls spaCy, which
  will not build here): the oracle vendors just `KModel` + `istftnet` + `modules` (torch/transformers/scipy,
  no spaCy), and the backend takes a phoneme string under `NFKInputPrompt` directly — a caller brings the
  grapheme→phoneme front end (`NFKMLXNeuralG2P` or espeak). The `@objc` `NFKMLXKokoro.backend(directoryURL:voiceName:)`
  returns an `NFKMLXSpeechBackend` (24 kHz WAV under `NFKOutputAudio`); a voicepack `.pt` is a bare tensor
  the native reader will not interpret, so it converts to a single-`voice` safetensors offline (the
  `Tools/kokoro-voice-to-safetensors` treatment), which `loadVoice` reads. The weights are
  `hexgrad/Kokoro-82M` (327 MB `kokoro-v1_0.pth` + `config.json` + `voices/*.pt`). A network saved in the
  directory as `kokoro-v1_0.safetensors` loads in place of the `.pth`.
- **Kokoro voices (2026-10-27).** A request names its voicepack under `NFKParameterVoice`; the build's
  `voiceName` is the default. The holder reads a named voicepack from `voices/` on first use and keeps
  it. A name is letters, digits, `_`, and `-` only, so a request cannot reach outside `voices/`.
  `NFKMLXKokoro.releaseVoiceNames` lists the release's 54 voicepacks (checked against the HF API tree at
  `f3ff357`, 28,264,709 bytes in all); the catalog lists them as the voice option's choices, titled by
  their prefix (language letter, then `f`/`m`). The download requires the default voicepack and fetches
  the other 53 as optional files, so a voicepack the server does not serve fails only the request that
  names it. Their measured sizes are in `NFKMLXCatalogMeasurements.swift`, and Kokoro's download is
  355,479,286 bytes. The validation store's `IK_VAL_KOKORO/voices` holds all 54.
  `testKokoroSpeaksTheVoiceARequestNames` checks exactly that naming the default voice changes nothing
  and another voice speaks differently.
- **Kokoro past 510 phonemes (2026-12-08).** The position table holds 512 ids, so `KModel.forward` refuses a
  string past 510 phonemes and the two boundary tokens. `synthesize(phonemes:voice:vocab:)` cuts a longer
  string with `NFKMLXKokoro.phonemeChunks(_:limit:)`, the character-level reading of `KPipeline.waterfall_last`:
  after the last of `! . ? …` within the limit, else `: ;`, else `, —`, a `)` or `”` right after the mark
  kept with it; else at the last space; else at the limit. Each piece speaks with the voicepack row of its own
  length and the waveforms join in order. The reference pipeline splits English text by its tokens and
  truncates other languages to 510 (kokoro 0.7.16); chunking every language is this port's choice, since the
  backend reads phonemes and knows no language. Strings within 510 run as before, so the parity records are
  unchanged. Tests: `NFKMLXKokoroChunkingTests`.
- **Kokoro symbols outside the vocabulary.** `KModel.forward` drops a symbol its vocabulary has no id for, and
  so does the port. The backend names the distinct dropped symbols, in order of first appearance, under
  `NFKMLXKokoroOutputKey.droppedSymbols`, and refuses text of which no symbol has an id
  (`NFKMLXKokoro.droppedSymbols(in:vocab:limit:)`). Tests: `NFKMLXKokoroChunkingTests`.
- **Speech cut at a token limit.** T3 writes at most 1000 speech tokens (`NFKMLXT3SamplingOptions.maximumTokens`),
  and the Qwen3-TTS talker its `NFKParameterMaxTokens`. Both backends write `NFKOutputFinishReason`: `length`
  when the loop ran to the limit without the stop token, `stop` otherwise. Tests:
  `NFKMLXChatterboxParameterKeyTests.testT3ReportsWhetherItReachedItsTokenLimit`,
  `NFKMLXQwen3TTSTests.testTheTalkerReportsWhetherItReachedItsTokenLimit`.
- **The requested sample rate is a resample (2026-12-08).** `NFKMLXSpeechConfiguration.hasFixedRate` marks a
  model that generates at its own rate: Kokoro and Chatterbox at 24 kHz, the FastSpeech2 voice and
  `NFKMLXTTS` at their vocoder's rate. A request's `NFKParameterSampleRate` used to relabel the WAV
  header over the same samples, which changed the speed and pitch; the backend now generates at the
  model's rate and resamples with `NFKMLXAudioRate.matched` (the polyphase resampler). A closure backend
  without the flag still generates at the requested rate. A rate outside 8000 to 192000 hertz is refused before
  the model runs, and a synthesis with no samples fails with `noOutput`. Tests:
  `NFKMLXSpeechBackendTests.testAFixedRateModelIsResampledToTheRequestedRate`,
  `testTheShippedVoicesDeclareTheirNativeRate`, `NFKMLXTTSTests.testTheSpeechBackendResamplesItsSpeechToARequestedRate`.
