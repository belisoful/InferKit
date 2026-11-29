#!/usr/bin/env python3
"""Builds a SkyReels V3 reference-to-video test-dev release: `Skywork/SkyReels-V3-R2V-14B`'s diffusers layout, file
names, key names, and stored dtypes at a small geometry with seeded random weights.

The release's transformer is 28.6 GB at bfloat16 and umT5-XXL 22.7 GB at float32, so the port's end-to-end parity is
measured on this directory instead: SkyReels-V3's own `WanSkyReelsA2WanT2VPipeline` (`IK_SKYREELS_V3_SRC`) and the
InferKitMLX generator both read it, and `run_reference.py skyreels_v3_r2v_pipeline --checkpoint <out>` records the
reference.

Each component is built by its reference class (SkyReels-V3's `SkyReelsA2WanI2v3DModel`, diffusers' `AutoencoderKLWan`,
transformers' `UMT5EncoderModel`) from the release's own `config.json` with only its size keys reduced, and saved by
that class's `save_pretrained`; the transformer's `_class_name` is set back to the release's `SkyReelsC1WanI2v3DModel`.
What stays at the released value: the umT5 vocabulary, the autoencoder's latent width, compression, and statistics,
and the transformer's channels, patch, and rotary settings. The scheduler, tokenizer, and `model_index.json` are the
release's own files, copied.

Usage (the `videoxfun` oracle env, `IK_SKYREELS_V3_SRC` set):
    make_testdev.py --release <the R2V release's small files> --out <dir>
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

import torch

TRANSFORMER = {"num_attention_heads": 2, "attention_head_dim": 24, "num_layers": 2, "ffn_dim": 96, "text_dim": 32}
TEXT_ENCODER = {"d_model": 32, "num_heads": 2, "d_kv": 16, "d_ff": 64, "num_layers": 2}
VAE = {"base_dim": 8}
COPIED = ["model_index.json", "scheduler/scheduler_config.json"]
COPIED_DIRECTORIES = ["tokenizer"]
DTYPES = {"transformer": torch.bfloat16, "text_encoder": torch.float32, "vae": torch.float32}
SEEDS = {"transformer": 901, "text_encoder": 903, "vae": 904}
SCALES = {"transformer": 0.05, "text_encoder": 0.1, "vae": 0.05}
SCALE_SUFFIXES = (".gamma", "norm.weight", "norm1.weight", "norm2.weight", "norm3.weight", "layer_norm.weight",
                  "norm_q.weight", "norm_k.weight", "final_layer_norm.weight")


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True, help="the release's small files, in its layout")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    release, out = arguments.release, arguments.out
    source = os.environ.get("IK_SKYREELS_V3_SRC")
    if not source:
        raise SystemExit("set IK_SKYREELS_V3_SRC")
    sys.path.insert(0, source)
    os.makedirs(out, exist_ok=False)

    from diffusers import AutoencoderKLWan
    from skyreels_v3.modules.reference_to_video.transformer import SkyReelsA2WanI2v3DModel
    from transformers import UMT5Config, UMT5EncoderModel

    for relative in COPIED:
        os.makedirs(os.path.dirname(os.path.join(out, relative)) or out, exist_ok=True)
        shutil.copyfile(os.path.join(release, relative), os.path.join(out, relative))
    for relative in COPIED_DIRECTORIES:
        shutil.copytree(os.path.join(release, relative), os.path.join(out, relative))

    transformer_config = reduced(os.path.join(release, "transformer/config.json"), TRANSFORMER)
    models = {"transformer": SkyReelsA2WanI2v3DModel.from_config(
        {k: v for k, v in transformer_config.items() if not k.startswith("_")})}
    models["vae"] = AutoencoderKLWan.from_config(reduced(os.path.join(release, "vae/config.json"), VAE))
    models["text_encoder"] = UMT5EncoderModel(UMT5Config(**reduced(
        os.path.join(release, "text_encoder/config.json"), TEXT_ENCODER)))
    for name, model in models.items():
        randomized(model.float(), name)
        model.to(DTYPES[name]).save_pretrained(os.path.join(out, name), safe_serialization=True)
    saved = os.path.join(out, "transformer", "config.json")
    with open(saved) as handle:
        config = json.load(handle)
    config["_class_name"] = transformer_config["_class_name"]
    with open(saved, "w") as handle:
        json.dump(config, handle, indent=2)

    manifest = {}
    for root, _, files in os.walk(out):
        for file in sorted(files):
            path = os.path.join(root, file)
            with open(path, "rb") as handle:
                manifest[os.path.relpath(path, out)] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(out, "testdev-manifest.json"), "w") as handle:
        json.dump({"geometry": {"transformer": TRANSFORMER, "text_encoder": TEXT_ENCODER, "vae": VAE},
                   "seeds": SEEDS, "sha256": manifest}, handle, indent=2, sort_keys=True)
    print(json.dumps({k: v[:16] for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    main()
