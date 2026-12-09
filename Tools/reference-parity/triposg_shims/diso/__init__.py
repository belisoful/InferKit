"""Import-time stand-in for diso (SarahWeiii/diso), whose DiffDMC and DiffMC build only with CUDA and are
licensed CC BY-NC 4.0. The TripoSG CPU oracle records the dense signed-distance grid the reference hands
DiffDMC and stops there. Calling either class passes the grid to `on_input`, when the oracle has set it, and
then raises `DisoInput`. `DisoInput` derives from BaseException, so the reference's `except Exception` around
the call lets it through to the oracle. Nothing here computes a surface."""

import torch

on_input = None


class DisoInput(BaseException):
    """Raised where diso would extract the surface."""

    def __init__(self):
        super().__init__("diso is not run: it builds only with CUDA and is licensed CC BY-NC 4.0")


class DiffDMC(torch.nn.Module):
    def __init__(self, dtype=torch.float32, *args, **kwargs):
        super().__init__()
        self.dtype = dtype

    def forward(self, grid, *args, **kwargs):
        if on_input is not None:
            on_input(grid, *args, **kwargs)
        raise DisoInput()


class DiffMC(DiffDMC):
    pass
