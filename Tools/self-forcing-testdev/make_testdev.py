#!/usr/bin/env python3
"""Builds a Self-Forcing test-dev release in the reference's own layout: the generator checkpoint beside the
Wan 2.1 directories its code reads, with the released file names, key names, and stored dtypes at a small
geometry with seeded random weights.

The release is `gdhe17/Self-Forcing`'s `checkpoints/self_forcing_dmd.pt` (5.68 GB, the causal generator's EMA
weights at float32) over `Wan-AI/Wan2.1-T2V-1.3B` (umT5-XXL, the Wan 2.1 autoencoder), and its distillation reads
`Wan-AI/Wan2.1-T2V-14B` as the teacher. The port's parity is measured on this directory instead: the reference's
`CausalInferencePipeline` and DMD trainer and the InferKitMLX generator all read it, and `run_reference.py
self_forcing_pipeline --checkpoint <out>` records the reference.

Layout, as the reference's relative paths name it:

- `wan_models/Wan2.1-T2V-1.3B/`: `config.json` with the size keys reduced (48 wide over 2 heads, 2 blocks, ffn 96,
  text 32; `text_dim` is added, the release states none), the base transformer as
  `diffusion_pytorch_model.safetensors` at float32 (the critic starts from it), umT5 at 32 wide over the released
  256,384-token vocabulary as `models_t5_umt5-xxl-enc-bf16.pth` at bfloat16, the Wan 2.1 autoencoder at its
  released width as `Wan2.1_VAE.pth` at float32, and the release's `google/umt5-xxl` tokenizer;
- `wan_models/Wan2.1-T2V-14B/`: the teacher's `config.json` and transformer at a different reduced geometry (64
  wide over 2 heads, 3 blocks, ffn 128), so a port that read the generator's geometry for the teacher fails;
- `checkpoints/self_forcing_dmd.pt`: `{"generator_ema": {"model.<name>": tensor}}` from the causal model at the
  1.3B geometry, its own seed, at float32.

What stays at the released value: the channel counts, the patch, the rotary table's length, the text length, the
vocabulary, and the autoencoder.

Usage (the `wans2v` oracle env, with `IK_SELF_FORCING_SRC` set):
    make_testdev.py --release <Wan2.1-T2V-1.3B small files> --teacher <Wan2.1-T2V-14B config dir> --out <dir>
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

import torch

GENERATOR = {"dim": 48, "num_heads": 2, "num_layers": 2, "ffn_dim": 96}
TEACHER = {"dim": 64, "num_heads": 2, "num_layers": 3, "ffn_dim": 128}
TEXT_DIM = 32
TEXT_ENCODER = {"dim": 32, "dim_attn": 32, "dim_ffn": 64, "num_heads": 2, "encoder_layers": 2, "decoder_layers": 2}
SEEDS = {"base": 601, "generator": 602, "teacher": 603, "text_encoder": 604, "vae": 605}
SCALE_SUFFIXES = (".gamma", "norm.weight", "norm1.weight", "norm2.weight", "norm3.weight", "norm_q.weight",
                  "norm_k.weight")


def reference():
    source = os.environ.get("IK_SELF_FORCING_SRC")
    if not source:
        raise SystemExit("set IK_SELF_FORCING_SRC")
    sys.path.insert(0, source)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import self_forcing_shims  # noqa: F401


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


def reduced_config(directory, overrides):
    with open(os.path.join(directory, "config.json")) as handle:
        config = json.load(handle)
    for key, value in overrides.items():
        if key not in config:
            raise SystemExit(f"{directory}/config.json has no {key}; the release's config changed")
        config[key] = value
    config["text_dim"] = TEXT_DIM
    return config


def arguments(config):
    return {k: config[k] for k in ("model_type", "text_len", "in_dim", "dim", "ffn_dim", "freq_dim", "text_dim",
                                   "out_dim", "num_heads", "num_layers", "eps")}


def write_transformer(model_class, config, seed, directory):
    from safetensors.torch import save_file
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    model = randomized(model_class(**arguments(config)).float(), seed, 0.05)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()},
              os.path.join(directory, "diffusion_pytorch_model.safetensors"))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True, help="Wan2.1-T2V-1.3B's small files, in its layout")
    parser.add_argument("--teacher", required=True, help="Wan2.1-T2V-14B's config.json directory")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    reference()
    from wan.modules.causal_model import CausalWanModel
    from wan.modules.model import WanModel
    from wan.modules.t5 import umt5_xxl
    from wan.modules.vae import WanVAE_

    base_directory = os.path.join(options.out, "wan_models", "Wan2.1-T2V-1.3B")
    base_config = reduced_config(options.release, GENERATOR)
    write_transformer(WanModel, base_config, SEEDS["base"], base_directory)
    write_transformer(WanModel, reduced_config(options.teacher, TEACHER), SEEDS["teacher"],
                      os.path.join(options.out, "wan_models", "Wan2.1-T2V-14B"))

    generator = randomized(CausalWanModel(**arguments(base_config)).float(), SEEDS["generator"], 0.05)
    os.makedirs(os.path.join(options.out, "checkpoints"), exist_ok=True)
    torch.save({"generator_ema": {"model." + k: v.contiguous() for k, v in generator.state_dict().items()}},
               os.path.join(options.out, "checkpoints", "self_forcing_dmd.pt"))

    text_encoder = randomized(umt5_xxl(encoder_only=True, return_tokenizer=False, **TEXT_ENCODER).float(),
                              SEEDS["text_encoder"], 0.1)
    torch.save({k: v.to(torch.bfloat16) for k, v in text_encoder.state_dict().items()},
               os.path.join(base_directory, "models_t5_umt5-xxl-enc-bf16.pth"))
    vae = WanVAE_(dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                  temperal_downsample=[False, True, True], dropout=0.0)
    torch.save(randomized(vae.float(), SEEDS["vae"], 0.05).state_dict(), os.path.join(base_directory, "Wan2.1_VAE.pth"))
    shutil.copytree(os.path.join(options.release, "google"), os.path.join(base_directory, "google"), dirs_exist_ok=True)

    manifest = {}
    for root, _, files in os.walk(options.out):
        for file in sorted(files):
            if file == "testdev-manifest.json":
                continue
            path = os.path.join(root, file)
            with open(path, "rb") as handle:
                manifest[os.path.relpath(path, options.out)] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(options.out, "testdev-manifest.json"), "w") as handle:
        json.dump({"geometry": {"generator": GENERATOR, "teacher": TEACHER, "text_dim": TEXT_DIM,
                                "text_encoder": TEXT_ENCODER},
                   "seeds": SEEDS, "sha256": manifest}, handle, indent=2, sort_keys=True)
    print(json.dumps({k: v[:16] for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    main()
