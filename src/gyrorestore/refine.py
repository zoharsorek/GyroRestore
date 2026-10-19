"""019 §13: post-refinement head after the unrolled solver.

out = x + f([x, y, H x - y, mask]); the last conv is zero-initialised, so the head starts as the
identity and the model at step 0 equals its backbone exactly. The data residual H x - y shows the
head where the operator (and so the solve) is wrong.
"""

import torch
from torch import Tensor, nn


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class RefineHead(nn.Module):
    def __init__(self, width: int = 64, blocks: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(10, width, 3, padding=1),
            *[Block(width) for _ in range(blocks)],
            nn.Conv2d(width, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, y: Tensor, residual: Tensor, mask: Tensor) -> Tensor:
        """C x H x W tensors (mask: 1 x H x W); returns the refined C x H x W image."""
        inputs = torch.cat([x, y, residual, mask.to(x.dtype)])[None]
        return x + self.net(inputs)[0]
