"""019 §31 RecipeNet v2: predicts the hand-tuned H recipe numbers (never the intrinsics) per image.

Outputs (SD-normalised, each 3·tanh(raw/3) so bounded at ±3 SD; zero-init last layer → exactly 0 at
init = the identity recipe): t_d, gyro bias (3), log OIS gain, rotation-pivot shift (2, px at width
1280), gyro–camera alignment dr (3, rad). Excluded: focal / principal point as calibration, planar
translation, moving objects, gyro white noise, RS readout (MotionBlur can't represent it).

Inputs: the s30 ×4 full-frame maps (9 ch: y γ, r0, PSF length, light_y, valid) + blind σ_n through a
ParamPredictor-style trunk, and the recorded model gyro rates (3 × 64 over the exposure) through a
small 1-D conv encoder. Trained decoupled (MSE on normalised labels, no restorer in the loop).
"""

import math

import torch
from torch import Tensor, nn

from gyrorestore.predictor import _block

FIELDS = (
    "t_d",
    "bias_x",
    "bias_y",
    "bias_z",
    "log_ois",
    "pivot_x",
    "pivot_y",
    "dr_x",
    "dr_y",
    "dr_z",
)
# SD of each label under the s30 table draw (draw_of: perturb.sample(clean=False) scaled by
# k ~ U[0, 1.5]): seeded Monte Carlo, 200k draws (random.Random(f"mc-{i}")), 27 Oct; log OIS 0.3094
# re-derived after scale() became log-linear (ois ** k; 20k draws; 0.3859 when linear),
# with the OIS_FLOOR clamp; dr analytic, radians(0.44°) · sqrt(E[k²] = 0.75) (the ±1.5° clip
# is at 3.4 SD: < 0.5 % on the SD).
# test_recipe_head re-checks them within 3 % on 20k draws.
SD = (5.168e-3, 8.644e-3, 8.649e-3, 8.635e-3, 0.3094, 79.92, 76.77, 6.65e-3, 6.65e-3, 6.65e-3)
BOUND = 3.0
OIS_FLOOR = 0.05  # perturb.scale can push the OIS gain ≤ 0 at k > 1.43 (≈ 0.06 % of draws)


def labels(p: dict) -> Tensor:
    """asdict(Perturbation) → the 10 SD-normalised labels."""
    dr = p.get("dr", (0.0, 0.0, 0.0))
    raw = [p["t_d"], *p["bias"], math.log(max(p["ois"], OIS_FLOOR)), *p["pivot"], *dr]
    return torch.tensor(raw, dtype=torch.float32) / torch.tensor(SD)


def to_correction(pred: Tensor) -> dict:
    """One 10-vector of normalised predictions → physical units, for perturb.corrected."""
    v = (pred.detach().double().cpu() * torch.tensor(SD, dtype=torch.float64)).tolist()
    return {"t_d": v[0], "bias": tuple(v[1:4]), "log_ois": v[4], "pivot": tuple(v[5:7]),
            "dr": tuple(v[7:10])}  # fmt: skip


class RecipeHead(nn.Module):
    """[9-ch ×4 map, σ_n, gyro 3×64] → 10 normalised recipe numbers, bounded ±3 SD."""

    def __init__(self, widths=(16, 32, 64, 96), gyro_width=64, hidden=128):
        super().__init__()
        chans = (10, *widths)
        self.image = nn.Sequential(*[_block(a, b) for a, b in zip(chans, chans[1:], strict=False)])
        g = gyro_width
        self.gyro = nn.Sequential(
            nn.Conv1d(9, g, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv1d(g, g, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv1d(g, g, 5, stride=2, padding=2), nn.ReLU(inplace=True),
        )  # fmt: skip
        self.head = nn.Sequential(nn.Linear(widths[-1] + g, hidden), nn.ReLU(inplace=True))
        self.out = nn.Linear(hidden, len(FIELDS))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, inputs: Tensor, sigma_n: Tensor, gyro: Tensor) -> Tensor:
        x = inputs.float()
        x = torch.cat([x[:, :6], torch.log1p(x[:, 6:7].clamp_min(0)) / 5, x[:, 7:]], 1)
        s = torch.log(sigma_n.float().clamp_min(1e-4)).view(-1, 1, 1, 1) / 5
        x = torch.cat([x, s.expand(-1, 1, *x.shape[-2:])], 1)
        g = gyro.float()
        mu, sd = g.mean(-1, keepdim=True), g.std(-1, keepdim=True).clamp_min(1e-6)
        g = torch.cat([(g - mu) / sd, mu.expand_as(g), sd.log().expand_as(g)], 1)
        h = torch.cat([self.image(x).mean((2, 3)), self.gyro(g).mean(-1)], 1)
        return BOUND * torch.tanh(self.out(self.head(h)) / BOUND)
