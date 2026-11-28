#!/usr/bin/env python3
"""Builds a Krea Realtime 14B test-dev release: `krea/krea-realtime-video`'s layout beside the
`Wan-AI/Wan2.1-T2V-14B-Diffusers` components its modular pipeline names, with the released file names, key
names, and stored dtypes at a small geometry with seeded random weights.

The release's transformer is 28.6 GB at float16, so the port's parity is measured on this directory instead: the
release's own modular blocks (`WanRTBlocks`, through `krea_rt_shims`) and the InferKitMLX generator both read it,
and `run_reference.py krea_rt_pipeline --checkpoint <out>` records the reference.

Layout:

- `krea-realtime-video/`: the release's `modular_model_index.json` and `modular_config.json` unchanged;
  `transformer/` with the release's `config.json`, its size keys reduced (48 wide over 2 heads, 2 blocks, ffn 96)
  and `text_dim` 32 added (the release states none, and the reference ignores it in a configuration), the
  weights in three shards with their index as the release shards them; and `krea-realtime-video-14b.safetensors`,
  the same weights under `model.` as the release's single file holds them. Both at float16, as released.
- `Wan2.1-T2V-14B-Diffusers/`: `text_encoder/` (transformers' `UMT5EncoderModel`, 32 wide over the released
  256,384-token vocabulary, at float32 as released), `vae/` (`AutoencoderKLWan` at a base width of 8, at float32),
  and the release's own `tokenizer/`, `scheduler/`, and `model_index.json`.

What stays at the released value: the channel counts, the patch, the rotary table's length, the text length, the
vocabulary, the autoencoder's latent width, compression, and statistics, and the pipeline's block and cache sizes.

Usage (the `wans2v` oracle env, `IK_VAL_KREA_RT_CODE` set):
    make_testdev.py --release <krea-realtime-video small files> --base <Wan2.1-T2V-14B-Diffusers small files> --out <dir>
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import krea_rt_shims  # noqa: E402

TRANSFORMER = {"dim": 48, "num_heads": 2, "num_layers": 2, "ffn_dim": 96}
TEXT_DIM = 32
TEXT_ENCODER = {"d_model": 32, "num_heads": 2, "d_kv": 16, "d_ff": 64, "num_layers": 2}
VAE = {"base_dim": 8}
SEEDS = {"transformer": 701, "text_encoder": 703, "vae": 704}
SCALES = {"transformer": 0.05, "text_encoder": 0.1, "vae": 0.05}
SCALE_SUFFIXES = (".gamma", "norm.weight", "norm1.weight", "norm2.weight", "norm3.weight", "layer_norm.weight",
                  "norm_q.weight", "norm_k.weight", "final_layer_norm.weight")
RELEASE_FILES = ["modular_model_index.json", "modular_config.json"]
BASE_FILES = ["model_index.json", "scheduler/scheduler_config.json"]


def reduced(path, overrides):
    with open(path) as handle:
        config = json.load(handle)
    for key, value in overrides.items():
        if key not in config:
            raise SystemExit(f"{path} has no {key}; the release's config changed")
        config[key] = value
    return config


def randomized(model, name):
    generator = torch.Generator().manual_seed(SEEDS[name])
    state = model.state_dict()
    for key in sorted(state):
        tensor = state[key]
        if not tensor.is_floating_point():
            continue
        noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
        state[key] = (1 + 0.1 * noise if key.endswith(SCALE_SUFFIXES) else SCALES[name] * noise).to(tensor.dtype)
    model.load_state_dict(state)
    return model


def write_transformer(causal, release, out):
    from safetensors.torch import save_file
    config = reduced(os.path.join(release, "transformer", "config.json"), TRANSFORMER)
    config["text_dim"] = TEXT_DIM
    directory = os.path.join(out, "transformer")
    os.makedirs(directory)
    with open(os.path.join(directory, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    arguments = {k: v for k, v in config.items() if not k.startswith("_") and k != "auto_map"}
    model = randomized(causal.CausalWanModel(**arguments).float(), "transformer")
    state = {k: v.to(torch.float16).contiguous() for k, v in model.state_dict().items()}
    if "freqs" in state:
        raise SystemExit("the transformer's state holds its rotary table; the release changed")
    # Three shards as the release's index orders them: the blocks split across the first two, the rest last.
    names = sorted(state)
    shards = [[k for k in names if k.startswith("blocks.0.")], [k for k in names if k.startswith("blocks.1.")],
              [k for k in names if not k.startswith("blocks.")]]
    weight_map = {}
    for index, keys in enumerate(shards):
        file = f"diffusion_pytorch_model-{index + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file({k: state[k] for k in keys}, os.path.join(directory, file), metadata={"format": "pt"})
        weight_map.update({k: file for k in keys})
    total = sum(v.numel() * v.element_size() for v in state.values())
    with open(os.path.join(directory, "diffusion_pytorch_model.safetensors.index.json"), "w") as handle:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, handle, indent=2)
    save_file({"model." + k: v for k, v in state.items()}, os.path.join(out, "krea-realtime-video-14b.safetensors"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True, help="krea/krea-realtime-video's small files, in its layout")
    parser.add_argument("--base", required=True, help="Wan-AI/Wan2.1-T2V-14B-Diffusers's small files")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    os.makedirs(options.out, exist_ok=False)
    krea_rt_shims.text_dim(TEXT_DIM)
    krea_rt_shims.load()
    import krea_rt.transformer.causal_model as causal
    from diffusers import AutoencoderKLWan
    from transformers import UMT5Config, UMT5EncoderModel

    release = os.path.join(options.out, "krea-realtime-video")
    base = os.path.join(options.out, "Wan2.1-T2V-14B-Diffusers")
    os.makedirs(release)
    for relative in RELEASE_FILES:
        shutil.copyfile(os.path.join(options.release, relative), os.path.join(release, relative))
    write_transformer(causal, options.release, release)

    os.makedirs(os.path.join(base, "scheduler"))
    for relative in BASE_FILES:
        shutil.copyfile(os.path.join(options.base, relative), os.path.join(base, relative))
    shutil.copytree(os.path.join(options.base, "tokenizer"), os.path.join(base, "tokenizer"))
    vae = AutoencoderKLWan.from_config(reduced(os.path.join(options.base, "vae", "config.json"), VAE))
    randomized(vae.float(), "vae").save_pretrained(os.path.join(base, "vae"), safe_serialization=True)
    text = UMT5EncoderModel(UMT5Config(**reduced(os.path.join(options.base, "text_encoder", "config.json"),
                                                  TEXT_ENCODER)))
    randomized(text.float(), "text_encoder").save_pretrained(os.path.join(base, "text_encoder"),
                                                             safe_serialization=True)

    manifest = {}
    for root, _, files in os.walk(options.out):
        for file in sorted(files):
            path = os.path.join(root, file)
            with open(path, "rb") as handle:
                manifest[os.path.relpath(path, options.out)] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(options.out, "testdev-manifest.json"), "w") as handle:
        json.dump({"geometry": {"transformer": TRANSFORMER, "text_dim": TEXT_DIM, "text_encoder": TEXT_ENCODER,
                                "vae": VAE},
                   "seeds": SEEDS, "sha256": manifest}, handle, indent=2, sort_keys=True)
    print(json.dumps({k: v[:16] for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    main()
