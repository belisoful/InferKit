"""Lets guandeh17/Self-Forcing's own code run on the CPU at float32, for the Self-Forcing oracles and test-dev
builder.

- `demo_utils.memory` evaluates `torch.cuda.current_device()` at import for the GUI demo's offloading helpers,
  which the inference and training paths call only when `low_memory` is set; it is replaced by a module whose
  `gpu` is the CPU and whose helpers raise when used.
- `WanTextEncoder.device` answers `torch.cuda.current_device()`, so without CUDA it answers `"cpu"`, and a tensor's
  `.cuda()` (the training rollout's timestep bookkeeping) returns the tensor.
- `flash_attention` and `attention` cast to bfloat16 (the SDPA fallback casts to its `dtype` argument, bfloat16 by
  default). Every module that bound either name gets an exact float substitute: torch's attention at the query's
  dtype over all queries, keys past `k_lens[b]` masked. A window or dropout raise, since the substitute does not
  model them. The substitute attends over copies of the keys and values, as the reference's cast copies them: the
  rollout's context pass overwrites the cache slots an exit forward attended over, and a view saved for backward
  would see the overwrite.
- `torch.distributed` is not initialized; `dist.broadcast` and `dist.get_rank` answer as a single rank.

Import this after `IK_SELF_FORCING_SRC` is on `sys.path`, then call `install()` after importing the reference.
"""

import sys
import types

import torch
import torch.distributed as dist

if not torch.cuda.is_available():
    torch.cuda.current_device = lambda: "cpu"
    # The rollout's bookkeeping moves the schedule's timesteps with `.cuda()`; on the CPU they stay.
    torch.Tensor.cuda = lambda self, *_, **__: self


def _memory_module():
    module = types.ModuleType("demo_utils.memory")
    module.cpu = torch.device("cpu")
    module.gpu = torch.device("cpu")
    module.gpu_complete_modules = []

    def unavailable(*_, **__):
        raise RuntimeError("demo_utils.memory reached on the Self-Forcing oracle path")

    module.get_cuda_free_memory_gb = unavailable
    module.move_model_to_device_with_memory_preservation = unavailable
    module.DynamicSwapInstaller = types.SimpleNamespace(install_model=unavailable, uninstall_model=unavailable)
    return module


sys.modules.setdefault("demo_utils.memory", _memory_module())

if not dist.is_initialized():
    dist.get_rank = lambda *_, **__: 0
    dist.broadcast = lambda tensor, *_, **__: tensor


def float_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None,
                    causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None,
                    fa_version=None):
    if dropout_p != 0.0 or tuple(window_size) != (-1, -1):
        raise RuntimeError("the float attention substitute models no dropout or window")
    if q_lens is not None and any(int(n) != q.size(1) for n in q_lens):
        raise RuntimeError("the float attention substitute models no padded queries")
    if q_scale is not None:
        q = q * q_scale
    mask = None
    if k_lens is not None:
        positions = torch.arange(k.size(1))
        mask = (positions[None, :] < torch.as_tensor(k_lens).view(-1, 1))[:, None, None, :]
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.to(q.dtype, copy=True).transpose(1, 2), v.to(q.dtype, copy=True).transpose(1, 2),
        attn_mask=mask,
        is_causal=causal, scale=softmax_scale)
    return out.transpose(1, 2).contiguous()


def install():
    """Rebinds `flash_attention` and `attention` in every loaded `wan` module that imported them."""
    import wan.modules.causal_model  # noqa: F401
    import wan.modules.model  # noqa: F401
    for name, module in list(sys.modules.items()):
        if not name.startswith("wan"):
            continue
        for attribute in ("flash_attention", "attention"):
            if callable(getattr(module, attribute, None)):
                setattr(module, attribute, float_attention)
