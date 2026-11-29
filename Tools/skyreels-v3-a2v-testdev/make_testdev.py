#!/usr/bin/env python3
"""Builds a SkyReels V3 talking-avatar test-dev release: `Skywork/SkyReels-V3-A2V-19B`'s original Wan layout, file
names, key names, and stored dtypes at a small geometry with seeded random weights.

The release is 56 GB (the 19B transformer at bfloat16, umT5-XXL, open-clip's ViT-H/14, the Wan 2.1 autoencoder, and
chinese-wav2vec2-base), so the port's end-to-end parity is measured on this directory: SkyReels-V3's own
`TalkingAvatarPipeline` and audio preprocessing (`IK_SKYREELS_V3_SRC`) and the InferKitMLX generator both read it, and
`run_reference.py skyreels_v3_a2v_pipeline --checkpoint <out>` records the reference.

Every component is built by its reference class and saved as the release stores it:

- the transformer (`skyreels_v3.modules.transformer_a2v.WanModel`) from the release's own `config.json` with the size
  keys reduced (48 wide over 2 heads, 2 blocks, ffn 96) and the audio projection's hidden width, token width, and
  token count reduced (32, 32, 4), as four shards under `diffusion_pytorch_model.safetensors.index.json` at bfloat16;
  `text_dim` and the audio keys are added to `config.json`, since `WanModel` reads them from its constructor;
- open-clip's ViT-H/14 (`skyreels_v3.modules.clip.clip_xlm_roberta_vit_h_14`) with its vision tower at the released
  1280 width, 16 heads, and 224-pixel input (the transformer's `img_emb` reads 1280) over 3 blocks, and its text tower
  at 32 wide over 1 block, as `models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth` at float16;
- the Wan 2.1 autoencoder (`skyreels_v3.modules.vae.WanVAE_`) at its released width, as `Wan2.1_VAE.pth` at float32;
- umT5 (`skyreels_v3.modules.t5.T5Encoder`) at 32 wide over the released 256,384-token vocabulary, as
  `models_t5_umt5-xxl-enc-bf16.pth` at bfloat16; the release's `google/umt5-xxl` tokenizer is copied;
- wav2vec2 (transformers' `Wav2Vec2ForPreTraining`) from the release's `chinese-wav2vec2-base/config.json` at its
  768 width and 12 layers (the audio projection reads 12 × 768 per frame) with the convolutional features at 32
  channels, the feed-forward at 64, and the positional convolution at 16 taps, saved by `save_pretrained`; the
  release's `preprocessor_config.json` is copied.

Usage (the `wans2v` or `videoxfun` oracle env, `IK_SKYREELS_V3_SRC` set):
    make_testdev.py --release <the A2V release's small files> --out <dir>
"""

import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import types

import torch

TRANSFORMER = {"dim": 48, "num_heads": 2, "num_layers": 2, "ffn_dim": 96}
AUDIO = {"intermediate_dim": 32, "output_dim": 32, "context_tokens": 4}
TEXT_DIM = 32
TEXT_ENCODER = {"vocab": 256384, "dim": 32, "dim_attn": 32, "dim_ffn": 64, "num_heads": 2, "num_layers": 2,
                "num_buckets": 32, "shared_pos": False, "dropout": 0.0}
CLIP = {"vision_layers": 3, "text_dim": 32, "text_heads": 2, "text_layers": 1, "embed_dim": 32}
VAE = {"dim": 96, "z_dim": 16, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_scales": [],
       "temperal_downsample": [False, True, True], "dropout": 0.0}
WAV2VEC2 = {"conv_dim": [32] * 7, "intermediate_size": 64, "num_conv_pos_embeddings": 16}
SHARDS = 4
SEEDS = {"transformer": 1101, "text_encoder": 1103, "vae": 1104, "clip": 1105, "wav2vec2": 1106}
SCALES = {"transformer": 0.05, "text_encoder": 0.1, "vae": 0.05, "clip": 0.05, "wav2vec2": 0.05}
SCALE_SUFFIXES = (".gamma", "norm.weight", "norm1.weight", "norm2.weight", "norm3.weight", "norm_q.weight",
                  "norm_k.weight", "norm_k_img.weight", "norm_x.weight", "layer_norm.weight", "pre_norm.weight",
                  "post_norm.weight", "proj.0.weight", "proj.4.weight", "ln_1.weight", "ln_2.weight")


def modules():
    """SkyReels-V3's modules, loaded without the package's other imports; xfuser and kornia, which the avatar modules
    import for paths this script does not run, are stubbed."""
    source = os.environ.get("IK_SKYREELS_V3_SRC")
    if not source:
        raise SystemExit("set IK_SKYREELS_V3_SRC")
    sys.path.insert(0, source)
    for name in ("skyreels_v3", "skyreels_v3.modules", "skyreels_v3.utils"):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(source, *name.split("."))]
        sys.modules[name] = package
    for name in ("xfuser", "xfuser.core", "xfuser.core.distributed", "kornia"):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
            stub.__path__ = []
            sys.modules[name] = stub
    sys.modules["xfuser.core.distributed"].get_sp_group = None
    loaded = {}
    for name in ("utils.avatar_util", "modules.attention", "modules.tokenizers", "modules.xlm_roberta", "modules.t5",
                 "modules.vae", "modules.clip", "modules.transformer_a2v"):
        qualified = f"skyreels_v3.{name}"
        spec = importlib.util.spec_from_file_location(qualified, os.path.join(source, "skyreels_v3", *name.split(".")) + ".py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        loaded[name.split(".")[-1]] = module
    return loaded


def randomized(model, seed, scale):
    generator = torch.Generator().manual_seed(seed)
    state = model.state_dict()
    for key in sorted(state):
        tensor = state[key]
        if not tensor.is_floating_point():
            continue
        noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
        state[key] = (1 + 0.1 * noise if key.endswith(SCALE_SUFFIXES) else scale * noise).to(tensor.dtype)
    model.load_state_dict(state)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True, help="the release's small files, in its layout")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    release, out = arguments.release, arguments.out
    os.makedirs(out, exist_ok=True)
    loaded = modules()
    from safetensors.torch import save_file
    from transformers import Wav2Vec2Config, Wav2Vec2ForPreTraining

    with open(os.path.join(release, "config.json")) as handle:
        config = json.load(handle)
    for key, value in TRANSFORMER.items():
        if key not in config:
            raise SystemExit(f"config.json has no {key}; the release's config changed")
        config[key] = value
    config["text_dim"] = TEXT_DIM
    config.update(AUDIO)
    with open(os.path.join(out, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    keys = ("model_type", "in_dim", "dim", "ffn_dim", "freq_dim", "text_dim", "out_dim", "num_heads", "num_layers", "eps",
            "text_len") + tuple(AUDIO)
    transformer = randomized(loaded["transformer_a2v"].WanModel(**{k: config[k] for k in keys}).float(),
                             SEEDS["transformer"], SCALES["transformer"])
    state = {k: v.to(torch.bfloat16).contiguous() for k, v in transformer.state_dict().items()}
    names = sorted(state)
    weight_map, total = {}, 0
    for shard in range(SHARDS):
        file = f"diffusion_pytorch_model-{shard + 1:05d}-of-{SHARDS:05d}.safetensors"
        part = {name: state[name] for name in names[shard::SHARDS]}
        save_file(part, os.path.join(out, file))
        for name, tensor in part.items():
            weight_map[name] = file
            total += tensor.numel() * tensor.element_size()
    with open(os.path.join(out, "diffusion_pytorch_model.safetensors.index.json"), "w") as handle:
        json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, handle, indent=2)

    clip, _ = loaded["clip"].clip_xlm_roberta_vit_h_14(pretrained=False, return_transforms=True,
                                                       return_tokenizer=False, dtype=torch.float32, device="cpu", **CLIP)
    randomized(clip.float(), SEEDS["clip"], SCALES["clip"])
    torch.save({k: v.to(torch.float16) for k, v in clip.state_dict().items()},
               os.path.join(out, "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"))

    vae = randomized(loaded["vae"].WanVAE_(**VAE).float(), SEEDS["vae"], SCALES["vae"])
    torch.save(vae.state_dict(), os.path.join(out, "Wan2.1_VAE.pth"))

    text_encoder = randomized(loaded["t5"].T5Encoder(**TEXT_ENCODER).float(), SEEDS["text_encoder"],
                              SCALES["text_encoder"])
    torch.save({k: v.to(torch.bfloat16) for k, v in text_encoder.state_dict().items()},
               os.path.join(out, "models_t5_umt5-xxl-enc-bf16.pth"))
    for directory in ("google", "xlm-roberta-large"):
        shutil.copytree(os.path.join(release, directory), os.path.join(out, directory), dirs_exist_ok=True)

    w2v_release = os.path.join(release, "chinese-wav2vec2-base")
    w2v_out = os.path.join(out, "chinese-wav2vec2-base")
    w2v_config = Wav2Vec2Config.from_pretrained(w2v_release)
    for key, value in WAV2VEC2.items():
        setattr(w2v_config, key, value)
    torch.manual_seed(SEEDS["wav2vec2"])
    wav2vec2 = randomized(Wav2Vec2ForPreTraining(w2v_config).float().eval(), SEEDS["wav2vec2"], SCALES["wav2vec2"])
    wav2vec2.save_pretrained(w2v_out, safe_serialization=False)
    shutil.copy(os.path.join(w2v_release, "preprocessor_config.json"), w2v_out)

    manifest = {}
    for root, _, files in os.walk(out):
        for file in sorted(files):
            if file == "testdev-manifest.json":
                continue
            path = os.path.join(root, file)
            with open(path, "rb") as handle:
                manifest[os.path.relpath(path, out)] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(out, "testdev-manifest.json"), "w") as handle:
        json.dump({"geometry": {"transformer": TRANSFORMER, "audio": AUDIO, "text_dim": TEXT_DIM,
                                "text_encoder": TEXT_ENCODER, "clip": CLIP, "vae": VAE, "wav2vec2": WAV2VEC2},
                   "seeds": SEEDS, "sha256": manifest}, handle, indent=2, sort_keys=True)
    print(json.dumps({k: v[:16] for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    main()
