#!/usr/bin/env python3
"""Builds a SkyReels V3 video-extension test-dev release: `Skywork/SkyReels-V3-V2V-14B`'s original Wan layout, file
names, key names, and stored dtypes at a small geometry with seeded random weights.

The release is 69 GB (two 14B transformers at bfloat16, umT5-XXL, the Wan 2.1 autoencoder), so the port's end-to-end
parity is measured on this directory: SkyReels-V3's own `SingleShotExtensionPipeline` and
`ShotSwitchingExtensionPipeline` (`IK_SKYREELS_V3_SRC`) and the InferKitMLX generator both read it, and
`run_reference.py skyreels_v3_v2v_pipeline --checkpoint <out>` records the reference.

Every component is built by SkyReels-V3's own class and saved as the release stores it:

- the two transformers (`skyreels_v3.modules.transformer.WanModel`) from the release's own `config.json` with the size
  keys reduced (48 wide over 2 heads, 2 blocks, ffn 96, text 32), each its own seed, as
  `transformer/diffusion_pytorch_model.safetensors` and `shot_transformer/diffusion_pytorch_model.safetensors` at
  bfloat16; the reduced `text_dim` is added to each `config.json`, since `WanModel` leaves it out of its configuration;
- the Wan 2.1 autoencoder (`skyreels_v3.modules.vae.WanVAE_`) at its released width, which `_video_vae` fixes, as
  `Wan2.1_VAE.pth` at float32;
- umT5 (`skyreels_v3.modules.t5.T5Encoder`) at 32 wide over the released 256,384-token vocabulary, as
  `models_t5_umt5-xxl-enc-bf16.pth` at bfloat16; the release's `google/umt5-xxl` tokenizer is copied.

What stays at the released value: the channel counts, the patch, the rotary settings, the autoencoder, and the
vocabulary.

Usage (the `videoxfun` oracle env, `IK_SKYREELS_V3_SRC` set):
    make_testdev.py --release <the V2V release's small files> --out <dir>
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import types

import torch

TRANSFORMER = {"dim": 48, "num_heads": 2, "num_layers": 2, "ffn_dim": 96}
TEXT_DIM = 32
TEXT_ENCODER = {"vocab": 256384, "dim": 32, "dim_attn": 32, "dim_ffn": 64, "num_heads": 2, "num_layers": 2,
                "num_buckets": 32, "shared_pos": False, "dropout": 0.0}
VAE = {"dim": 96, "z_dim": 16, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_scales": [],
       "temperal_downsample": [False, True, True], "dropout": 0.0}
TRANSFORMERS = ("transformer", "shot_transformer")
SEEDS = {"transformer": 1001, "shot_transformer": 1002, "text_encoder": 1003, "vae": 1004}
SCALES = {"transformer": 0.05, "shot_transformer": 0.05, "text_encoder": 0.1, "vae": 0.05}
SCALE_SUFFIXES = (".gamma", "norm.weight", "norm1.weight", "norm2.weight", "norm3.weight", "norm_q.weight",
                  "norm_k.weight")


def modules():
    """SkyReels-V3's transformer, autoencoder, and umT5 modules, loaded without the package's other imports."""
    source = os.environ.get("IK_SKYREELS_V3_SRC")
    if not source:
        raise SystemExit("set IK_SKYREELS_V3_SRC")
    sys.path.insert(0, source)
    for name in ("skyreels_v3", "skyreels_v3.modules"):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(source, *name.split("."))]
        sys.modules[name] = package
    loaded = {}
    for name in ("attention", "tokenizers", "t5", "vae", "transformer"):
        qualified = f"skyreels_v3.modules.{name}"
        spec = importlib.util.spec_from_file_location(qualified, os.path.join(source, "skyreels_v3", "modules", name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        loaded[name] = module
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

    for name in TRANSFORMERS:
        with open(os.path.join(release, name, "config.json")) as handle:
            config = json.load(handle)
        for key, value in TRANSFORMER.items():
            if key not in config:
                raise SystemExit(f"{name}/config.json has no {key}; the release's config changed")
            config[key] = value
        config["text_dim"] = TEXT_DIM
        os.makedirs(os.path.join(out, name), exist_ok=True)
        with open(os.path.join(out, name, "config.json"), "w") as handle:
            json.dump(config, handle, indent=2)
        arguments = {k: config[k] for k in ("model_type", "in_dim", "dim", "ffn_dim", "freq_dim", "text_dim", "out_dim",
                                            "num_heads", "num_layers", "eps", "text_len")}
        transformer = randomized(loaded["transformer"].WanModel(**arguments).float(), SEEDS[name], SCALES[name])
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in transformer.state_dict().items()},
                  os.path.join(out, name, "diffusion_pytorch_model.safetensors"))

    vae = randomized(loaded["vae"].WanVAE_(**VAE).float(), SEEDS["vae"], SCALES["vae"])
    torch.save(vae.state_dict(), os.path.join(out, "Wan2.1_VAE.pth"))

    text_encoder = randomized(loaded["t5"].T5Encoder(**TEXT_ENCODER).float(), SEEDS["text_encoder"],
                              SCALES["text_encoder"])
    torch.save({k: v.to(torch.bfloat16) for k, v in text_encoder.state_dict().items()},
               os.path.join(out, "models_t5_umt5-xxl-enc-bf16.pth"))
    shutil.copytree(os.path.join(release, "google"), os.path.join(out, "google"), dirs_exist_ok=True)

    manifest = {}
    for root, _, files in os.walk(out):
        for file in sorted(files):
            if file == "testdev-manifest.json":
                continue
            path = os.path.join(root, file)
            with open(path, "rb") as handle:
                manifest[os.path.relpath(path, out)] = hashlib.sha256(handle.read()).hexdigest()
    with open(os.path.join(out, "testdev-manifest.json"), "w") as handle:
        json.dump({"geometry": {"transformer": TRANSFORMER, "text_dim": TEXT_DIM, "text_encoder": TEXT_ENCODER,
                                "vae": VAE},
                   "seeds": SEEDS, "sha256": manifest}, handle, indent=2, sort_keys=True)
    print(json.dumps({k: v[:16] for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    main()
