"""Lets krea/krea-realtime-video's own modular blocks and causal transformer run on the CPU at float32, at a
test-dev geometry, for the Krea Realtime oracles and test-dev builder.

The release's code is a directory of remote-code modules (`modular_blocks.py` and its steps, `transformer/`)
whose imports are relative, so `load()` imports it as the package `krea_rt` from `IK_VAL_KREA_RT_CODE`. What
changes, each the smallest change that runs the reference unaltered at another size and dtype:

- `CausalWanSelfAttention.forward` places the cached frames by a fixed `frame_seqlen = 1560`, the token count
  of one 480 × 832 latent frame. The line is replaced by the one it comments out, the grid's own count
  (`math.prod(grid_sizes[0][1:])`), which equals 1560 at 480 × 832.
- `CausalWanModel` lists `text_dim` in `ignore_for_config`, so a configuration's `text_dim` never reaches the
  constructor and every load builds the 4096-wide text embedding. `text_dim(n)` sets the constructor's default.
- The KV-cache recompute attends with flex attention under a block mask; on the CPU each mask is formed densely,
  as `get_block_mask`'s own `attention_mask` states it, and torch's attention runs over it.
- `attention` and `flash_attention` cast to bfloat16, and the cross-attention's fallback casts to bfloat16 inline.
  Every module that bound either name gets an exact float substitute at the query's dtype over copies of the keys
  and values (the cache's slots are written in place), and the cross-attention takes the `flash_attention` branch.
- `sinusoidal_embedding_1d` places its table on `torch.cuda.current_device()`; without CUDA that is the CPU.
- The recompute's first context frame is encoded after `.half()`, which matches the release's float16 autoencoder;
  at float32 the frame is cast to the autoencoder's own dtype.

Call `load()` before importing anything from `krea_rt`.
"""

import importlib.util
import math
import os
import sys

import torch

PACKAGE = "krea_rt"

if not torch.cuda.is_available():
    torch.cuda.current_device = lambda: "cpu"


def _package(name, directory):
    spec = importlib.util.spec_from_file_location(name, os.path.join(directory, "__init__.py"),
                                                  submodule_search_locations=[directory])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _patched_module(name, path, replacements):
    with open(path) as handle:
        source = handle.read()
    for old, new in replacements:
        if source.count(old) != 1:
            raise SystemExit(f"{path}: expected one '{old}', found {source.count(old)}; the release changed")
        source = source.replace(old, new)
    spec = importlib.util.spec_from_loader(name, loader=None, origin=path)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = path
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def float_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None,
                    causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None,
                    fa_version=None):
    if dropout_p != 0.0 or tuple(window_size) != (-1, -1) or causal:
        raise RuntimeError("the float attention substitute models no dropout, window, or causal mask")
    if q_lens is not None or k_lens is not None:
        raise RuntimeError("the float attention substitute models no padded lengths")
    if q_scale is not None:
        q = q * q_scale
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.to(q.dtype, copy=True).transpose(1, 2), v.to(q.dtype, copy=True).transpose(1, 2),
        scale=softmax_scale)
    return out.transpose(1, 2).contiguous()


def dense_block_mask(device, num_frames=21, frame_seqlen=1560, num_frame_per_block=3, local_attn_size=-1):
    """`get_block_mask`'s mask as a boolean `[L, L]` over the padded length: each token attends to every token
    before the end of its block, and to itself."""
    total_length = num_frames * frame_seqlen
    padded_length = math.ceil(total_length / 128) * 128 - total_length
    full = total_length + padded_length
    ends = torch.zeros(full, dtype=torch.long)
    block = frame_seqlen * num_frame_per_block
    for start in range(0, total_length, block):
        ends[start:start + block] = start + block
    q_index = torch.arange(full).unsqueeze(1)
    kv_index = torch.arange(full).unsqueeze(0)
    if local_attn_size == -1:
        return (kv_index < ends[q_index]) | (q_index == kv_index)
    window = ends[q_index] - local_attn_size * frame_seqlen
    return ((kv_index < ends[q_index]) & (kv_index >= window)) | (q_index == kv_index)


def dense_flex_attention(query, key, value, block_mask=None, kernel_options=None, **_):
    return torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=block_mask)


TEXT_DIM = [4096]


def text_dim(n):
    """Sets the text width `load()` gives `CausalWanModel`'s constructor; call it before `load()`."""
    TEXT_DIM[0] = n


def load():
    """Imports the release's code as `krea_rt`, with the substitutions above; returns the package."""
    directory = os.environ.get("IK_VAL_KREA_RT_CODE")
    if not directory:
        raise SystemExit("set IK_VAL_KREA_RT_CODE (krea/krea-realtime-video's code files)")
    if PACKAGE in sys.modules:
        return sys.modules[PACKAGE]
    package = _package(PACKAGE, directory)
    _package(f"{PACKAGE}.transformer", os.path.join(directory, "transformer"))
    import importlib
    model = importlib.import_module(f"{PACKAGE}.transformer.model")
    attention = importlib.import_module(f"{PACKAGE}.transformer.attention")
    causal = _patched_module(f"{PACKAGE}.transformer.causal_model",
                             os.path.join(directory, "transformer", "causal_model.py"),
                             [("            frame_seqlen = 1560\n",
                               "            frame_seqlen = math.prod(grid_sizes[0][1:]).item()\n")])
    for module in (model, attention, causal):
        for name in ("attention", "flash_attention"):
            if hasattr(module, name):
                setattr(module, name, float_attention)
    model.FLASH_ATTN_2_AVAILABLE = True
    model.SAGEATTN_AVAILABLE = False
    causal.get_block_mask = dense_block_mask
    causal.flex_attention = dense_flex_attention

    wrapped = causal.CausalWanModel.__init__.__wrapped__
    names = wrapped.__code__.co_varnames[1:wrapped.__code__.co_argcount]
    defaults = list(wrapped.__defaults__)
    defaults[list(names).index("text_dim") - (len(names) - len(defaults))] = TEXT_DIM[0]
    wrapped.__defaults__ = tuple(defaults)

    _patched_module(f"{PACKAGE}.before_denoise", os.path.join(directory, "before_denoise.py"),
                    [("frames=block_state.frame_cache_context[0].half()",
                      "frames=block_state.frame_cache_context[0].to(components.vae.dtype)")])
    importlib.import_module(f"{PACKAGE}.modular_blocks")
    return package
