"""BiRefNet in the place of BriaRMBG (RMBG-1.4, whose weights are licensed for non-commercial use only) in
TripoSG's `load_image`, which runs the mask net when an image has no valid alpha.

The reference's `rmbg` hands the net its 1024² torchvision-resized image normalized with mean 0.5 and std 1,
x − 0.5, and reads `net(image)[0][0]`. This net adds 0.5 back, applies BiRefNet's own ImageNet
normalization, runs BiRefNet, and returns `([sigmoid of the last logit, [1, 1, 1024, 1024]], [])`, the shape
`load_image`'s resize back reads. Everything after the probability is the reference's own code."""

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BiRefNetRMBG(torch.nn.Module):
    def __init__(self, birefnet):
        super().__init__()
        self.birefnet = birefnet
        self.on_mask = None
        self.calls = 0

    def forward(self, normalized):
        if self.birefnet is None:
            raise RuntimeError("the BiRefNet stand-in for RMBG-1.4 was released before this image needed a mask")
        pixels = normalized + 0.5
        mean = torch.tensor(IMAGENET_MEAN, dtype=pixels.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=pixels.dtype).view(1, 3, 1, 1)
        logit = self.birefnet((pixels - mean) / std)[-1]
        probability = torch.sigmoid(logit)
        self.calls += 1
        if self.on_mask is not None:
            self.on_mask(pixels, logit, probability)
        return [probability], []
