"""Two independent PMA roles around the original one-stage model-based chain."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gyrorestore import hprime
from gyrorestore._vendor.psistar.set_pooling import PMA
from gyrorestore.chain import LAMBDA, shown
from gyrorestore.drunet import sigma_u_from_quantiles
from gyrorestore.spatial_blur import SpatialMotionBlur, SpatialSolve
from gyrorestore.unified import trajectory_grid

LOG_WEIGHT_BOUND = math.log(2)
ARMS = ("baseline", "describe", "reweight", "both")


def device(module):
    return next(module.parameters()).device


class PatchPMA(nn.Module):
    """Fixed-seed attention over patch trajectories; linear in number of time samples.

    Four learned queries pool image-conditioned displacement/time embeddings. No
    quadratic SAB; time stays attached to each element. Units: d in pixels /32,
    t normalized to exposure [0,1]. Physical masses bias the pooling logits.
    """

    def __init__(self, dim=16, seeds=4):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.GELU())
        self.embed = nn.Sequential(nn.Linear(11, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pool = PMA(dim=dim, num_heads=2, num_outputs=seeds, dropout=0.0)
        self.dim, self.seeds = dim, seeds

    def forward(self, poses, masses, image, grid):
        displacement = trajectory_grid(poses, image.shape[-2:], grid).to(image)
        n, count, _ = displacement.shape
        time = torch.linspace(0, 1, count, device=image.device, dtype=image.dtype)
        local = F.adaptive_avg_pool2d(self.image(image[None]), grid)[0].flatten(1).T
        tokens = self.embed(
            torch.cat(
                (
                    displacement / 32,
                    time[None, :, None].expand(n, -1, 1),
                    local[:, None].expand(-1, count, -1),
                ),
                -1,
            )
        )
        log_mass = masses.to(image).log()  # exact zero mass -> -inf, never invent exposure
        bias = log_mass[None, None].expand(n * 2, self.seeds, -1)
        pooled = self.pool(tokens, attention_bias=bias)
        return tokens, pooled


class ExposurePMA(nn.Module):
    """PMA context predicts bounded corrections to each patch's integration weights."""

    def __init__(self, dim=16, bound=LOG_WEIGHT_BOUND):
        super().__init__()
        if bound <= 0:
            raise ValueError("log-weight bound must be positive")
        self.encoder = PatchPMA(dim)
        self.score = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        self.bound = bound

    def forward(self, poses, masses, image, grid):
        tokens, pooled = self.encoder(poses, masses, image, grid)
        context = pooled.mean(1)[:, None].expand_as(tokens)
        scores = self.bound * torch.tanh(self.score(torch.cat((tokens, context), -1))[..., 0])
        scores = scores.T.reshape(1, len(masses), *grid)
        scores = F.interpolate(scores, size=image.shape[-2:], mode="bilinear", align_corners=False)[
            0
        ]
        weighted = masses.to(scores)[:, None, None] * scores.exp()
        return weighted / weighted.sum(0, keepdim=True), scores


class DualPMAChain(nn.Module):
    """Original RecipeNet/predictor -> one CG -> DRUNet -> conditioned refiner.

    Descriptor attention never changes the operator. Reweighting changes exposure
    coefficients, not homographies or their temporal order. All arms preserve the
    original noise-map setting and detached operator diagonals/residual features.
    """

    def __init__(self, chain, arm="baseline", cell=32, dim=16, seed=56):
        super().__init__()
        if arm not in ARMS or cell < 1:
            raise ValueError("require a registered arm and positive cell size")
        self.chain, self.arm, self.cell = chain, arm, cell
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.descriptor = PatchPMA(dim)
            self.description_stem = nn.Conv2d(4 * dim, chain.refiner.intro.out_channels, 1)
            nn.init.zeros_(self.description_stem.weight)
            nn.init.zeros_(self.description_stem.bias)
            self.reweighter = ExposurePMA(dim)
        self.descriptor.requires_grad_(arm in ("describe", "both"))
        self.description_stem.requires_grad_(arm in ("describe", "both"))
        self.reweighter.requires_grad_(arm in ("reweight", "both"))

    def refine(self, s, z, residual, light, valid, description):
        c, ref = self.chain, self.chain.refiner
        parts = [shown(s), shown(z), residual, *([light] if c.refiner_light else []), valid]
        inputs = torch.cat(parts, 1)
        size = inputs.shape[-2:]
        pad = (0, -size[1] % ref.multiple, 0, -size[0] % ref.multiple)
        h = ref.intro(F.pad(inputs, pad, mode="replicate"))
        if description is not None:
            features = F.interpolate(description, size=size, mode="bilinear", align_corners=False)
            h = h + self.description_stem(F.pad(features, pad, mode="replicate"))
        skips = []
        for encoder, down in zip(ref.encoders, ref.down, strict=True):
            h = encoder(h)
            skips.append(h)
            h = down(h)
        h = ref.middle(h)
        for up, decoder, skip in zip(ref.ups, ref.decoders, reversed(skips), strict=True):
            h = decoder(up(h) + skip)
        return z + ref.outro(h)[..., : size[0], : size[1]]

    def forward(self, item, cg_steps=300):
        c = self.chain
        rd, sd, fd = device(c.recipe), device(c.drunet), device(c.refiner)
        pred = c.predict_recipe(*(item[k][None].to(rd) for k in ("inputs_h", "sigma_n", "gyro")))
        ls, lc = c.predict_params(item["inputs_h"][None].to(rd), item["sigma_n"][None].to(rd), pred)
        poses, masses = hprime.poses(item["geometry"], pred[0])
        shape = tuple(item["y"].shape[-2:])
        grid = tuple(math.ceil(v / self.cell) for v in shape)
        description = None
        if self.arm in ("describe", "both"):
            dd = device(self.descriptor)
            _, pooled = self.descriptor(poses.to(dd), masses.to(dd), item["y"].to(dd), grid)
            description = pooled.reshape(*grid, -1).permute(2, 0, 1)[None].to(fd)
        if self.arm in ("reweight", "both"):
            wd = device(self.reweighter)
            alpha, scores = self.reweighter(poses.to(wd), masses.to(wd), item["y"].to(wd), grid)
            alpha = alpha.to(sd)
        else:
            alpha = (masses / masses.sum()).float().to(sd)[:, None, None].expand(-1, *shape)
            scores = alpha.new_zeros(())
        poses, masses = poses.float().to(sd), masses.float().to(sd)
        op = SpatialMotionBlur(
            poses, masses, alpha, shape, cache_entries=250_000_000, gather_adjoint=True
        )
        support = op.mask & ~item["light"][0].bool().to(sd)
        if not support.any():
            raise ValueError("empty live data support")
        y = item["y"].to(sd)
        sigma255, weight = ls[0].exp().to(sd), lc[0].exp().clamp(max=1).to(sd)
        rho = LAMBDA * item["sigma_n"].to(sd).clamp_min(0.001).square() / (sigma255 / 255).square()
        stats = {}
        c.cg_stats = [stats]
        solved = SpatialSolve.apply(
            weight, rho, y, support[None].expand_as(y).to(y), poses, alpha, op, cg_steps, stats
        )
        sigma_u = sigma_u_from_quantiles(item["sigma_u_q"].to(sd), sigma255 / 255)
        if c.noise_map:
            sigma_u = sigma_u * op.noise_factor(support, weight, rho)
        z = c.denoise(solved[None], sigma_u)
        # Frozen numerical operator: residual gradients reach solved, not its poses/weights.
        residual = op.adjoint(op.forward(solved) - y)[None]
        final = self.refine(
            solved[None].to(fd),
            z.to(fd),
            residual.to(fd),
            item["light"][None].to(fd),
            op.mask[None, None].to(fd).float(),
            description,
        )
        return dict(
            final=final,
            denoised=z,
            solved=solved[None],
            recipe=pred,
            scores=scores,
            alpha=alpha,
            poses=poses,
            support=support,
            valid=op.mask,
            sigma_u=sigma_u,
            stats=stats,
        )
