"""One differentiable native-gyro chain, with explicit linear/gamma image interfaces."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from gyrorestore import kernel_set
from gyrorestore.drunet import GAMMA, GAMMA_EPS

ACTIVE = (0, 1, 2, 3, 7, 8, 9)
ARCHITECTURE = (
    "RecipeNet -> ordered native field + bounded NativePMA -> GDN -> frozen DRUNet "
    "with learned convex trust -> fresh linear RGB Refiner"
)


def device_of(module):
    return next(module.parameters()).device


def trajectory_grid(h, shape, grid):
    """Full-image pixel displacement at regular coarse-cell centres (CPU geometry)."""
    yy, xx = torch.meshgrid(
        *[
            torch.arange(c, dtype=h.dtype, device=h.device) * (n / c) + (n / c - 1) / 2
            for n, c in zip(shape, grid, strict=True)
        ],
        indexing="ij",
    )
    p = torch.stack([xx.flatten(), yy.flatten(), torch.ones_like(xx).flatten()])
    q = h @ p
    return (q[:, :2] / q[:, 2:] - p[:2]).permute(2, 0, 1)


def native_field(item, pred):
    """Eight ordered displacements; real data preserves the released zero-correction field."""
    case = None if item.get("case") is None else int(item["case"])
    f = kernel_set.native_field(
        item["geometry"], case, *map(int, item["box"]), tuple(item["y"].shape[-2:]), pred
    )[None]
    if "native_anchor" in item:
        f = f - item["native_zero"] + item["native_anchor"]
    return f


class DenoiseRefine(nn.Module):
    """Frozen gamma-domain DRUNet, learned convex trust, and a linear-RGB refiner.

    Both added stages initially pass the restorer output through exactly. The
    denoiser noise level is a conservative delta-method estimate from observed
    linear RGB, capped to the 1..25/255 gamma range. The trust parameter is
    projected to [0,1] after optimizer steps. Frozen weights still permit input
    gradients; checkpointing bounds activation memory during training.
    """

    def __init__(self, denoiser, refiner):
        super().__init__()
        self.denoiser = denoiser.eval().requires_grad_(False)
        self.refiner = refiner
        self.trust = nn.Parameter(torch.tensor(0.0))

    def train(self, mode=True):
        super().train(mode)
        self.denoiser.eval()
        return self

    def forward(self, restored, observed, sigma_n):
        height, width = restored.shape[-2:]
        u = restored.clamp_min(GAMMA_EPS).pow(1 / GAMMA)
        # Estimate from the observation, detached from restoration and its target.
        derivative = observed.detach().clamp_min(0.01).pow(1 / GAMMA - 1) / GAMMA
        noise = (sigma_n * derivative.median()).clamp(1 / 255, 25 / 255)
        pad = (0, -width % 8, 0, -height % 8)
        padded = F.pad(u, pad, mode="replicate")
        noise_map = noise.expand(len(u), 1, *padded.shape[-2:])
        inputs = torch.cat([padded, noise_map], 1)
        if self.training and inputs.requires_grad:
            denoised = checkpoint(self.denoiser, inputs, use_reentrant=False)
        else:
            denoised = self.denoiser(inputs)
        denoised = denoised[..., :height, :width].clamp_min(0).pow(GAMMA)
        z = restored + self.trust.clamp(0, 1) * (denoised - restored)
        return self.refiner(z), z, denoised


class UnifiedNativeChain(nn.Module):
    """RecipeNet → native PMA → GDN → DRUNet trust blend → refiner.

    A single state_dict contains every component. Device placement can be hybrid
    (CPU deformable convolution, MPS learned modules) without detaching gradients.
    `use_gyro=False` is a matched zero-field ablation, not an independent SOTA model.
    """

    def __init__(self, recipe, pma, restorer, post):
        super().__init__()
        self.recipe, self.pma, self.restorer, self.post = recipe, pma, restorer, post

    def motion(self, item, use_gyro=True):
        rd, pd = device_of(self.recipe), device_of(self.pma)
        if not use_gyro:
            h, w = item["y"].shape[-2:]
            return torch.zeros(1, 16, h // 2, w // 2), torch.zeros(10), torch.zeros(1)
        pred, _ = self.recipe.with_scale(
            *(item[k][None].to(rd) for k in ("inputs_h", "sigma_n", "gyro"))
        )
        keep = pred.new_zeros(10)
        keep[list(ACTIVE)] = 1
        pred = (pred * keep)[0]
        f = native_field(item, pred).to(pd)
        h, t, mass = kernel_set.trajectory(item["geometry"], pred, pred.new_tensor(1.0))
        shape = tuple(item["y"].shape[-2:])
        grid = tuple(math.ceil(n / 32) for n in shape)
        delta = self.pma(
            trajectory_grid(h, shape, grid)[None].float().to(pd),
            t[None].float().to(pd),
            mass[None].float().to(pd),
            item["y"][None].to(pd),
            f,
            grid,
        )
        return f + delta, pred, delta

    def forward(self, item, use_gyro=True):
        f, pred, delta = self.motion(item, use_gyro)
        rd, pd = device_of(self.restorer), device_of(self.post)
        f = f.to(rd)
        restored = self.restorer(item["y"][None].to(rd), f, f, 100)
        final, z, denoised = self.post(
            restored.to(pd), item["y"][None].to(pd), item["sigma_n"].to(pd)
        )
        return dict(
            final=final,
            restored=restored,
            blended=z,
            denoised=denoised,
            field=f,
            recipe=pred,
            delta=delta,
        )


def load_unified(path, *, expected_sha256, module_device="cpu", restorer_device="cpu"):
    """Load a complete §52 inference model without original initialization checkpoints.

    PMA stays on CPU to support arbitrary real-image adaptive-pooling dimensions.
    Other learned modules can use MPS; the default is portable CPU inference.
    Geometry/preprocessing remain explicit caller inputs, as during training.
    """
    from gyrorestore import gyrodeblur
    from gyrorestore.drunet import DRUNet
    from gyrorestore.intake import sha256
    from gyrorestore.native_adapter import NativePMA
    from gyrorestore.refine import Refiner

    if sha256(path) != expected_sha256:
        raise ValueError("unified checkpoint checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["protocol"]["architecture"] != ARCHITECTURE:
        raise ValueError("unsupported unified architecture")
    model = UnifiedNativeChain(
        kernel_set.UncertainRecipeHead(),
        NativePMA(detail=True),
        gyrodeblur.network(),
        DenoiseRefine(
            DRUNet(channels=3), Refiner(width=16, encoder=(1, 1, 2), decoder=(1, 1, 1), middle=2)
        ),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.recipe.to(module_device)
    model.restorer.to(restorer_device)
    model.post.to(module_device)
    return model.eval().requires_grad_(False)
