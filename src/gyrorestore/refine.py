"""019 §13: post-refinement head after the unrolled solver (literature_reviewer design, 19 Oct).

A small NAFNet U-Net (Chen et al., ECCV 2022; 3 down-samplings, widths 32/64/128, bottleneck 256,
≈ 2.2 M params) with one residual FFT block at the bottleneck (Mao et al., AAAI 2023) for a global
receptive field. Inputs, all derived from the inputs only:
x (the solver output), y, the data-term gradient H^T(Hx - y) in latent coordinates, the residual
Hx - y, the operator's valid mask and a saturation indicator from y (never the oracle sat_mask).
out = x + f(...); the last conv is zero-initialised, so step 0 equals the backbone exactly.
"""

import torch
from torch import Tensor, nn

CHANNELS = 14  # x, y, H^T(Hx - y), Hx - y (3 each), valid mask, saturation indicator
SATURATED = 0.98


class LayerNorm2d(nn.GroupNorm):
    def __init__(self, width: int):
        super().__init__(1, width)


class SimpleGate(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.mix = nn.Sequential(
            LayerNorm2d(width),
            nn.Conv2d(width, 2 * width, 1),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width),
            SimpleGate(),
        )
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1))
        self.project = nn.Conv2d(width, width, 1)
        self.ffn = nn.Sequential(
            LayerNorm2d(width),
            nn.Conv2d(width, 2 * width, 1),
            SimpleGate(),
            nn.Conv2d(width, width, 1),
        )
        self.beta = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        h = self.mix(x)
        x = x + self.beta * self.project(h * self.attention(h))
        return x + self.gamma * self.ffn(x)


class FFTBlock(nn.Module):
    """Residual FFT-ReLU block: a 1x1 conv pair on the real/imaginary spectrum (global reach)."""

    def __init__(self, width: int):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Conv2d(2 * width, 2 * width, 1), nn.ReLU(), nn.Conv2d(2 * width, 2 * width, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        src = x.to(self.spectral[0].weight.dtype)  # FFT outside bf16 autocast
        with torch.autocast(x.device.type, enabled=False):
            f = torch.fft.rfft2(src, norm="ortho")
            f = self.spectral(torch.cat([f.real, f.imag], 1))
            real, imag = f.chunk(2, dim=1)
            out = torch.fft.irfft2(torch.complex(real, imag), s=(h, w), norm="ortho")
        return x + out.to(x.dtype)


class RefineHead(nn.Module):
    def __init__(
        self,
        width: int = 32,
        encoder=(1, 1, 2, 2),
        decoder=(1, 1, 1, 1),
        middle: int = 2,
        channels: int = CHANNELS,  # 019 §27: + early-stage channels
        out_channels: int = 3,  # 019 §30: 1 for the trust-weight map
    ):
        super().__init__()
        self.intro = nn.Conv2d(channels, width, 3, padding=1)
        self.down, self.encoders, self.ups, self.decoders = (nn.ModuleList() for _ in range(4))
        for n in encoder:
            self.encoders.append(nn.Sequential(*[NAFBlock(width) for _ in range(n)]))
            self.down.append(nn.Conv2d(width, 2 * width, 2, stride=2))
            width *= 2
        self.middle = nn.Sequential(*[NAFBlock(width) for _ in range(middle)], FFTBlock(width))
        for n in decoder:
            self.ups.append(nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.PixelShuffle(2)))
            width //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(width) for _ in range(n)]))
        self.outro = nn.Conv2d(width, out_channels, 3, padding=1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)
        self.multiple = 2 ** len(encoder)

    def features(self, x: Tensor, y: Tensor, op, valid: Tensor) -> Tensor:
        """The 14 input channels for C x H x W x and y; op: the MotionBlur; valid: H x W bool."""
        residual = op.forward(x) - y
        saturated = (y >= SATURATED).any(0, keepdim=True).to(x.dtype)
        spread = (op.adjoint(saturated.expand(3, -1, -1))[:1] > 0).to(x.dtype)  # along the blur
        return torch.cat([x, y, op.adjoint(residual), residual, valid[None].to(x.dtype), spread])

    def correction(self, inputs: Tensor) -> Tensor:
        """N x 14 x H x W features -> N x 3 x H x W correction (any H, W: padded, cropped back)."""
        size = inputs.shape[-2:]
        pad = [0, -size[1] % self.multiple, 0, -size[0] % self.multiple]
        h, skips = self.intro(torch.nn.functional.pad(inputs, pad, mode="replicate")), []
        for encoder, down in zip(self.encoders, self.down, strict=True):
            h = encoder(h)
            skips.append(h)
            h = down(h)
        h = self.middle(h)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            h = decoder(up(h) + skip)
        return self.outro(h)[..., : size[0], : size[1]]

    def forward(self, x: Tensor, y: Tensor, op, valid: Tensor) -> Tensor:
        """C x H x W x and y; op: the MotionBlur; valid: H x W bool -> the refined image."""
        return x + self.correction(self.features(x, y, op, valid)[None])[0]


class Refiner(nn.Module):
    """019 §16: the minimal x_K-only refiner, out = x + f(x). A NAFNet U-Net (3 down-samplings, no
    FFT block, so 256² training and full-frame eval see the same operator); it never sees y or any
    y-derived channel, so it cannot bypass the solver. Zero-init last conv: step 0 = the backbone.
    (RecipeNet, the other §16 module, is deferred to the real track by the auditor.)"""

    def __init__(self, width: int = 32, encoder=(2, 2, 4), decoder=(1, 1, 1), middle: int = 4):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.down, self.encoders, self.ups, self.decoders = (nn.ModuleList() for _ in range(4))
        for n in encoder:
            self.encoders.append(nn.Sequential(*[NAFBlock(width) for _ in range(n)]))
            self.down.append(nn.Conv2d(width, 2 * width, 2, stride=2))
            width *= 2
        self.middle = nn.Sequential(*[NAFBlock(width) for _ in range(middle)])
        for n in decoder:
            self.ups.append(nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.PixelShuffle(2)))
            width //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(width) for _ in range(n)]))
        self.outro = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.outro.weight)
        nn.init.zeros_(self.outro.bias)
        self.multiple = 2 ** len(encoder)

    def forward(self, x: Tensor) -> Tensor:
        """C x H x W or N x C x H x W (any H, W: replicate-padded, cropped back) -> refined x."""
        single = x.ndim == 3
        h = x[None] if single else x
        size = h.shape[-2:]
        pad = [0, -size[1] % self.multiple, 0, -size[0] % self.multiple]
        f, skips = self.intro(torch.nn.functional.pad(h, pad, mode="replicate")), []
        for encoder, down in zip(self.encoders, self.down, strict=True):
            f = encoder(f)
            skips.append(f)
            f = down(f)
        f = self.middle(f)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            f = decoder(up(f) + skip)
        out = h + self.outro(f)[..., : size[0], : size[1]]
        return out[0] if single else out

    @classmethod
    def from_state(cls, state: dict, prefix: str = "refiner.") -> "Refiner":
        """Rebuild the architecture from a state dict's keys (width from the intro conv, block
        counts from the indices), so checkpoints need no side config."""

        def blocks(part):
            ids = {
                tuple(k[len(prefix + part) :].split(".")[:2])
                for k in state
                if k.startswith(prefix + part)
            }
            n = max(int(a) for a, _ in ids) + 1
            return tuple(len({b for a, b in ids if int(a) == i}) for i in range(n))

        middle = {
            k[len(prefix + "middle.") :].split(".")[0]
            for k in state
            if k.startswith(prefix + "middle.")
        }
        return cls(
            width=state[prefix + "intro.weight"].shape[0],
            encoder=blocks("encoders."),
            decoder=blocks("decoders."),
            middle=len(middle),
        )
