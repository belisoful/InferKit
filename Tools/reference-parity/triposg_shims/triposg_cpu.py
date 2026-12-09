"""CPU placement for the TripoSG reference (VAST-AI-Research/TripoSG), whose preprocessing and extraction
name CUDA outright: `scripts/image_process.py` and `scripts/inference_vae.py` call `.cuda()` on tensors, and
`triposg/inference_utils.py`'s `expand_edge_region_fast` allocates with `device='cuda'`. `install` makes
`Tensor.cuda` return the tensor unchanged and gives `inference_utils` a `torch` whose `zeros` places a
`device='cuda'` allocation on the CPU.

`install` also gives `inference_utils` an `nn` whose `Conv3d` is `SlabConv3d`. The flash extraction dilates its
octree masks with a 3³ all-ones `Conv3d`, and this torch build has no oneDNN on arm64, so its CPU convolution
builds a 27-row column buffer the size of the whole grid: 13.9 GB at the final 505³ level. `SlabConv3d` runs
the same convolution over slabs of the first spatial axis. The masks hold small integers, whose sums are exact
in float32 in any order, so the result is the whole-grid result bit for bit. Every other attribute is torch's
own, so the arithmetic, dtypes, and shapes are the reference's."""

import torch
import torch.nn.functional as F

SLAB_PLANES = 16
SLAB_THRESHOLD = 1 << 24


class Proxy:
    """A module stand-in: the given overrides, and the wrapped module's attributes for everything else."""

    def __init__(self, module, **overrides):
        self.__dict__["_module"] = module
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self.__dict__["_module"], name)


class SlabConv3d(torch.nn.Conv3d):
    """`Conv3d` over slabs of `SLAB_PLANES` output planes when a grid holds more than `SLAB_THRESHOLD` voxels;
    stride 1, dilation 1, one group, and zero padding only."""

    def forward(self, x):
        if x.shape[-3] * x.shape[-2] * x.shape[-1] <= SLAB_THRESHOLD:
            return super().forward(x)
        if (self.stride != (1, 1, 1) or self.dilation != (1, 1, 1) or self.groups != 1
                or self.padding_mode != "zeros" or isinstance(self.padding, str)):
            raise NotImplementedError("SlabConv3d covers the extraction's stride-1, zero-padded dilation only")
        depth, pad = x.shape[-3], self.padding[0]
        padded = F.pad(x, (0, 0, 0, 0, pad, pad))
        halo = self.kernel_size[0] - 1
        slabs = [F.conv3d(padded[..., start:min(start + SLAB_PLANES, depth) + halo, :, :], self.weight, self.bias,
                          1, (0, self.padding[1], self.padding[2]))
                 for start in range(0, depth, SLAB_PLANES)]
        return torch.cat(slabs, dim=-3)


def _on_cpu(kwargs):
    device = kwargs.get("device")
    if device is not None and str(device).startswith("cuda"):
        kwargs["device"] = "cpu"
    return kwargs


def install(inference_utils):
    torch.Tensor.cuda = lambda self, *args, **kwargs: self

    def zeros(*args, **kwargs):
        return torch.zeros(*args, **_on_cpu(kwargs))

    inference_utils.torch = Proxy(torch, zeros=zeros)
    inference_utils.nn = Proxy(torch.nn, Conv3d=SlabConv3d)
