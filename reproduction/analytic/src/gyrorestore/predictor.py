"""019 §30 step 2: a learned per-image (σ, c) predictor for the frozen 1-stage pipeline.

Trained against a precomputed per-sample loss table over GRID_SIGMA × GRID_C (auditor f202e64):
the loss is the table L1 bilinearly interpolated in (log σ, log c) at the predicted point.

Output map, exact at init (zero-init last layer → u = v = 0 → (σ 49, c 1.0)):
- log σ = m + w·tanh(u / w), w = (log 255 − m) for u ≥ 0 and (m − log 10) for u < 0; m = log 49.
  Slope 1 at u = 0 on both sides, so the map is C¹ and stays inside [10, 255].
- c: g = (softplus(0) − softplus(−β v)) / β (g(0) = 0 exactly, slope ½ at v = 0, g ≤ log 2 / β),
  then log c = L·tanh(g / L) for g < 0 (L = log 50, floor c = 0.02). With β = 20,
  c ≤ 2^(1/20) ≈ 1.035; interp_table clamps to the grid, so above c = 1 the table reads its c = 1
  edge with zero c-gradient.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Widened 27 Oct (quantisation check: optima past σ 140 and below c 0.1 in 13/20 crops).
GRID_SIGMA = (10, 20, 35, 49, 70, 100, 140, 200, 255)  # ×1/255
GRID_C = (0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0)
LOG_S = torch.tensor(GRID_SIGMA, dtype=torch.float64).log()
LOG_C = torch.tensor(GRID_C, dtype=torch.float64).log()
S0, C0, BETA = 49.0, 1.0, 20.0


def sigma_map(u: Tensor, sigma_max: float = GRID_SIGMA[-1]) -> Tensor:
    """log σ inside [10, sigma_max] (×1/255); the §32 task-level run caps σ at 140."""
    m, lo, hi = math.log(S0), float(LOG_S[0]), math.log(sigma_max)
    up, down = hi - m, m - lo
    return m + torch.where(u >= 0, up * torch.tanh(u / up), down * torch.tanh(u / down))


def sigma_inverse(sigma: float, sigma_max: float = GRID_SIGMA[-1]) -> float:
    """u with sigma_map(u) = log σ (σ strictly inside the range)."""
    m, lo, hi = math.log(S0), float(LOG_S[0]), math.log(sigma_max)
    d = math.log(sigma) - m
    w = hi - m if d >= 0 else m - lo
    return w * math.atanh(d / w)


def c_inverse(c: float) -> float:
    """v with c_map(v) = log c (c in (0.02, 1); the g < 0 branch, C0 = 1)."""
    span = math.log(C0) - float(LOG_C[0])
    g = span * math.atanh((math.log(c) - math.log(C0)) / span)
    return -math.log(math.expm1(math.log(2) - BETA * g)) / BETA


def c_map(v: Tensor) -> Tensor:
    zero = F.softplus(torch.zeros_like(v))
    g = (zero - F.softplus(-BETA * v)) / BETA
    span = math.log(C0) - float(LOG_C[0])
    return math.log(C0) + torch.where(g < 0, span * torch.tanh(g / span), g)


def interp_table(table: Tensor, log_sigma: Tensor, log_c: Tensor) -> Tensor:
    """table B×S×C on (LOG_S, LOG_C) → batched bilinear value at (log σ, log c), clamped to grid."""
    gs, gc = LOG_S.to(table), LOG_C.to(table)

    def axis(x, g):
        x = x.to(table).clamp(g[0], g[-1])
        i = (torch.searchsorted(g, x.detach().contiguous(), right=True) - 1).clamp(0, len(g) - 2)
        return i, (x - g[i]) / (g[i + 1] - g[i])

    (i, t), (j, s) = axis(log_sigma, gs), axis(log_c, gc)
    b = torch.arange(table.shape[0], device=table.device)
    v00, v01 = table[b, i, j], table[b, i, j + 1]
    v10, v11 = table[b, i + 1, j], table[b, i + 1, j + 1]
    return (1 - t) * ((1 - s) * v00 + s * v01) + t * ((1 - s) * v10 + s * v11)


def _block(cin, cout):
    # No GroupNorm / BatchNorm: per-sample normalisation would erase global magnitudes (residual
    # energy, σ_u level), which are exactly the signal the (σ, c) choice depends on.
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class ParamPredictor(nn.Module):
    """[9-ch full-frame map (y γ 3, r0 3, psf_len, light_y, valid), σ_u] → (log σ, log c).

    recipe_dim > 0 (019 §32 fully joint): RecipeNet's outputs also enter the hidden layer through
    a zero-initialised linear map, so at init the output is bit-identical to recipe_dim = 0."""

    def __init__(self, widths=(16, 32, 64, 96), hidden=64, recipe_dim=0,
                 sigma_max=GRID_SIGMA[-1], init=None, valley=False):  # fmt: skip
        """sigma_max: σ cap (×1/255). init: (σ, c) the step-0 output (the zero-initialised last
        layer's bias); None keeps (49, 1.0). valley (019 §32 item 7): the c pre-activation is
        shifted by −2·(log σ − log σ_init)/k (k = d log c/dv at init), so near init the first
        output moves along the solve's c·σ² valley and the second moves c/ρ alone; the init
        output is unchanged."""
        super().__init__()
        self.sigma_max = float(sigma_max)
        chans = (10, *widths)
        self.encoder = nn.Sequential(
            *[_block(a, b) for a, b in zip(chans, chans[1:], strict=False)]
        )
        self.head = nn.Sequential(nn.Linear(widths[-1], hidden), nn.ReLU(inplace=True))
        self.out = nn.Linear(hidden, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if init is not None:
            with torch.no_grad():
                self.out.bias.copy_(torch.tensor([sigma_inverse(init[0], self.sigma_max),
                                                  c_inverse(init[1])]))  # fmt: skip
        self.valley = valley
        with torch.no_grad():  # the init point's log σ and the slope of c_map there
            u0, v0 = self.out.bias.double()
            self.register_buffer("log_s0", sigma_map(u0, self.sigma_max).float(), persistent=False)
            v = v0.clone().requires_grad_(True)
        with torch.enable_grad():
            (slope,) = torch.autograd.grad(c_map(v), v)
        self.register_buffer("c_slope", slope.float(), persistent=False)
        self.recipe = nn.Linear(recipe_dim, hidden) if recipe_dim else None
        if self.recipe is not None:
            nn.init.zeros_(self.recipe.weight)
            nn.init.zeros_(self.recipe.bias)

    @classmethod
    def from_state(cls, state: dict) -> "ParamPredictor":
        """A predictor shaped like a state_dict (recipe_dim from "recipe.weight"), loaded.

        state: a ParamPredictor state_dict.
        Returns: the loaded predictor.
        """
        recipe = state.get("recipe.weight")
        model = cls(recipe_dim=0 if recipe is None else int(recipe.shape[1]))
        model.load_state_dict(state)
        return model

    def forward(
        self, inputs: Tensor, sigma_u: Tensor, recipe: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        x = inputs.float()
        x = torch.cat([x[:, :6], torch.log1p(x[:, 6:7].clamp_min(0)) / 5, x[:, 7:]], 1)
        s = torch.log(sigma_u.float().clamp_min(1e-4)).view(-1, 1, 1, 1) / 5
        x = torch.cat([x, s.expand(-1, 1, *x.shape[-2:])], 1)
        features = self.encoder(x).mean((2, 3))
        if self.recipe is None:
            hidden = self.head(features)
        else:
            hidden = self.head[1](self.head[0](features) + self.recipe(recipe.float()))
        u, v = self.out(hidden).unbind(1)
        log_s = sigma_map(u, self.sigma_max)
        if self.valley:
            v = v - 2 * (log_s - self.log_s0) / self.c_slope
        return log_s, c_map(v)
