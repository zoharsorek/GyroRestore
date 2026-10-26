"""019 §27 denoiser adapter: frozen DRUNet + LoRA (encoder and body) + a zero-init side stem.

Auditor-approved plan (019 b40acbc, 15f8105): every pretrained weight is frozen; LoRA (B = 0) on
each conv of m_down1–3 and m_body; m_head, m_up*, m_tail untouched. A side stem sees
[DRUNet's 4-channel input, cond = (r 3, light_y 1)] and adds into m_head's features through a
zero-init 1×1 conv. Both zero inits make the untrained adapter equal plain DRUNet bit for bit.

Call path (drop-in for DRUNet inside drunet.gamma_denoise / denoise, which pad to ×8 and call
`model(x)`): set `adapter.cond` to the UNPADDED N×4×H×W condition (r, light_y; same H×W as the
image) before the call; forward replicate-pads it to x's padded size like gamma_denoise pads
the image. `cond=None` (the default) means zeros.

    adapter.cond = torch.cat([r, light])[None]
    z = gamma_denoise(adapter, x, sigma, sigma_map=False)
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn

from gyrorestore.drunet import DRUNet

ENCODER = ("m_down1", "m_down2", "m_down3", "m_body")


class LoRAConv2d(nn.Module):
    """conv(x) + B(A(x)); A copies conv's kernel / stride / padding, B is a zero-init 1×1."""

    def __init__(self, conv: nn.Conv2d, rank: int):
        super().__init__()
        self.conv = conv.requires_grad_(False)
        self.a = nn.Conv2d(
            conv.in_channels, rank, conv.kernel_size, conv.stride, conv.padding, bias=False
        )
        nn.init.kaiming_uniform_(self.a.weight, a=5**0.5)  # nn.Conv2d's default init
        self.b = nn.Conv2d(rank, conv.out_channels, 1, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.conv(x) + self.b(self.a(x))


def _separable(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.Conv2d(cin, cout, 1)
    )


class AdaptedDRUNet(nn.Module):
    def __init__(self, drunet: DRUNet, rank: int = 4, stem_width: int = 464, cond_channels=4):
        super().__init__()
        drunet = self.net = copy.deepcopy(drunet).requires_grad_(False)  # caller's stays plain
        for name in ENCODER:
            for block in getattr(drunet, name):
                convs = block.res if hasattr(block, "res") else None
                if convs is None:  # the stride-2 down conv
                    continue
                for i, layer in enumerate(convs):
                    if isinstance(layer, nn.Conv2d):
                        convs[i] = LoRAConv2d(layer, rank)
            seq = getattr(drunet, name)
            if isinstance(seq[-1], nn.Conv2d):
                seq[-1] = LoRAConv2d(seq[-1], rank)
        cin = drunet.m_head.in_channels + cond_channels
        self.stem = nn.Sequential(
            _separable(cin, stem_width), nn.ReLU(), _separable(stem_width, stem_width), nn.ReLU()
        )
        self.inject = nn.Conv2d(stem_width, drunet.m_head.out_channels, 1, bias=False)
        nn.init.zeros_(self.inject.weight)
        self.cond_channels, self.cond = cond_channels, None

    @property
    def m_tail(self):  # drunet.denoise reads the channel count from it
        return self.net.m_tail

    def forward(self, x, cond=None):
        cond = self.cond if cond is None else cond
        if cond is None:
            cond = x.new_zeros(x.shape[0], self.cond_channels, *x.shape[-2:])
        else:
            h, w = cond.shape[-2:]
            cond = F.pad(cond, (0, x.shape[-1] - w, 0, x.shape[-2] - h), mode="replicate")
        n = self.net
        x1 = n.m_head(x) + self.inject(self.stem(torch.cat([x, cond], 1)))
        x2 = n.m_down1(x1)
        x3 = n.m_down2(x2)
        x4 = n.m_down3(x3)
        x = n.m_body(x4)
        x = n.m_up3(x + x4)
        x = n.m_up2(x + x3)
        x = n.m_up1(x + x2)
        return n.m_tail(x + x1)

    def trainable_state(self):
        """The adapter's own weights only (a checkpoint); load with strict=False."""
        return {k: p.detach().clone() for k, p in self.named_parameters() if p.requires_grad}


def param_report(model: AdaptedDRUNet):
    count = {"stem": sum(p.numel() for p in [*model.stem.parameters(), model.inject.weight])}
    for name in ENCODER:
        key = "lora_body" if name == "m_body" else f"lora_{name[2:]}"
        count[key] = sum(
            p.numel() for p in getattr(model.net, name).parameters() if p.requires_grad
        )
    count["total"] = sum(count.values())
    return count
