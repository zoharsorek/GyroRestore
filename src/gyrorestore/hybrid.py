"""019 §77t: GyroDeblurNet-capacity residual compensator on top of the physics chain.

The released GyroDeblurNet (NAFNet, width 32) with its intro conv widened to take the physics
inputs [x_phys, r = M(y − H′x_phys), M] next to y; the new input weights start at zero. The
forward is GyroDeblurNet's own (alpha = 1, one field) with the output anchored on `anchor`:
  G  input y only, anchor y          (GDN as released at init)
  E  input [y, x_phys, r, M], anchor y (GDN at init: early fusion of the physics)
  C  input [y, x_phys, r, M], anchor x_phys, last conv zero (the chain at init: the network
     learns to compensate the physics output from the residual)
"""

import torch
from torch import Tensor, nn

from gyrorestore import gyrodeblur

ARMS = ("G", "E", "C")
EXTRA = 7  # x_phys (3), r (3), M (1)


class Hybrid(nn.Module):
    def __init__(self, arm: str, checkpoint: str | None = None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.arm = arm
        net = gyrodeblur.network()
        if checkpoint is not None:
            if gyrodeblur.sha256(checkpoint) != gyrodeblur.CHECKPOINT_SHA256:
                raise ValueError("GyroDeblurNet checkpoint checksum mismatch")
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if arm != "G":
            old = net.intro
            new = nn.Conv2d(3 + EXTRA, old.out_channels, 3, padding=1)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3] = old.weight
                new.bias.copy_(old.bias)
            net.intro = new
        if arm == "C":
            nn.init.zeros_(net.ending.weight)
            nn.init.zeros_(net.ending.bias)
        self.net = net
        self.train()

    def train(self, mode: bool = True) -> "Hybrid":
        """BatchNorm (GDN's spatial attention) stays on its released running statistics: a
        batch-8 fine-tune would otherwise change the init and the statistics (G/E = GDN at init)."""
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, y: Tensor, field: Tensor, x_phys: Tensor | None = None,
                hx_phys: Tensor | None = None, mask: Tensor | None = None) -> Tensor:  # fmt: skip
        """B×3×H×W y (H, W divisible by 8), B×16×H/2×W/2 field; physics B×3/B×1 for E and C."""
        if any(n % self.net.padder_size for n in y.shape[-2:]):
            raise ValueError("height and width must be divisible by 8")
        inp, anchor = y, y
        if self.arm != "G":
            inp = torch.cat([y, x_phys, (y - hx_phys) * mask, mask], 1)
            anchor = x_phys if self.arm == "C" else y
        n = self.net
        x, gyro = n.intro(inp), n.intro_gyro(field)
        encs = []
        stages = zip(n.encoders, n.downs, n.gyro_refine_blks, strict=True)
        for idx, (enc, down, refine) in enumerate(stages):
            x = enc(x)
            encs.append(x)
            if idx != 0:
                gyro = refine(x, gyro)
            x = down(x)
        for mid, deblur in zip(n.middle_blks, n.gyro_deblurring_blks, strict=False):
            x = mid(x)
            x, gyro = deblur(x, gyro)
        for dec, up, skip in zip(n.decoders, n.ups, encs[::-1], strict=True):
            x = dec(up(x) + skip)
        return n.ending(x) + anchor
