"""019 §32 joint training: the corrected crop operator H′ as a differentiable function of RecipeNet.

Today's numpy path (examples/s32_hprime.py) is r27_refiner.operator(case, perturb.corrected(p,
to_correction(pred))) → s30_table.crop_op: shifted_rates (t_d by linear interpolation) →
model_rates (+bias, +white noise, R(dr), ÷OIS) → fair_field (+supplement noise n, the vendored
GyroDeblurNet generator: 8 interval rotations → 9 knots K R K⁻¹ centred on mid-exposure, centre
shift d, encode) → converted("unshift") (decode, fit_shift, −d̂, Slerp to P poses, inv) →
pivot_focal → crop conjugation. This module ports it to torch so the image loss reaches all 10
recipe fields.

Skipped: centre shift → encode → decode → fit_shift → unshift. The shift d is fitted back out of the
field, so the round trip is the identity on the 9 knots up to fit_shift's miss: ≤ 2e-4 px over the
frame on 4 cases (29 Oct), but up to 2.3e-3 px over a crop (tests/test_hprime.py, 20 crops) when the
corrected motion is small and d̂ misses d by ~0.2 px. The Slerp starts from the generator's knots,
i.e. the exact-d operator the numpy path approximates. P (and so the trapezoid weights) is fixed per
record; numpy re-derives it from the path length (piecewise constant: zero gradient anyway).
Non-differentiable only at gyro-sample kinks of the t_d interpolation (one-sided slope there).

Rotation rule (019 §32 timing fix, 31 Oct): `knots` is R1, the rule that rendered S's blur (paper
§4.1 "interpolated by eight times"; chosen over the trapezoid rule on 24 patches, 5fc68be; the
render script is unreleased): rates linear ×8 per gyro interval, 80 left-edge steps of Δt/8.
The released CMF code (`knots_cmf`; 8 left-edge steps of 1.25 Δt) lags it by ≈ 2.7 ms. `knots_cmf`
stays the parity reference for the numpy field path; GyroDeblurNet's input field is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from gyrorestore.recipe import interp, so3_exp, supplement_corruption
from gyrorestore.recipe_head import SD

FAIR_SEED_OFFSET = 1_000_000  # examples/s_fair_eval.SEED_OFFSET: fair_field's supplement draw
WINDOW = (20, 31)  # r27.shifted_rates reads raw gyro samples [s − 20, s + 31)
KNOTS = 9
OPERATOR = "r1"  # knots() render rule (07851f8); records derived from H′ store and assert it


@dataclass(frozen=True)
class Geometry:
    """Everything H′ needs for one (case, draw, crop) that RecipeNet cannot change (float64).

    times: M raw gyro sample times (s, from the frame's first window timestamp); rates: M×3 raw.
    frame: the 11 window timestamps (s, same origin); white: 11×3 GDN white-noise draw (already
    × its magnitude); noise: 11×3 fair_field supplement noise (added after ÷OIS).
    t_d, bias (3), ois, pivot (2), focal, dr (3): the true Perturbation's fields (world vs model).
    k: 3×3 S intrinsics; box: (top, left) of the crop; count: P poses.
    """

    times: Tensor
    rates: Tensor
    frame: Tensor
    white: Tensor
    noise: Tensor
    t_d: Tensor
    bias: Tensor
    ois: Tensor
    pivot: Tensor
    focal: Tensor
    dr: Tensor
    k: Tensor
    box: tuple[int, int]
    count: int


def stream(root) -> tuple[list[int], tuple[np.ndarray, np.ndarray]]:
    """examples/s_fair_eval.stream (src cannot import examples/): window starts and the S train
    gyro stream (timestamps ns, N×3 rates).

    root: the GyroBlur-Synth directory.
    """
    from pathlib import Path

    root = Path(root)
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [r.split() for r in (root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    return starts, (times, np.array([[float(v) for v in r[1:]] for r in rows]))


def sampled(homographies: Tensor, n: int = 384, k: int = 9) -> Tensor:
    """Pixel coordinates the poses sample on a k×k grid over an n² crop (P×2×k²): the metric of
    H′ agreement (dataset assert) and of the pose error vs the true-corrected H′."""
    ys, xs = torch.meshgrid(*[torch.linspace(0, n - 1, k, dtype=homographies.dtype)] * 2,
                            indexing="ij")  # fmt: skip
    grid = torch.stack([xs.ravel(), ys.ravel(), torch.ones(k * k, dtype=homographies.dtype)])
    q = homographies @ grid.to(homographies.device)
    return q[:, :2] / q[:, 2:]


def geometry(case: int, draw: int, p, box, count: int, starts, st, k) -> Geometry:
    """A record's Geometry from the gyro stream, with the numpy path's own seeded draws.

    case, draw: the sample (seeds r27.model_rates' white noise and fair_field's supplement noise).
    p: its perturb.Perturbation (s30_table.draw_of), or a dict from asdict (the record's
        "perturbation").
    box: the record's crop box (top, left, ...).
    count: P, the crop operator's pose count (len(record["crop_weights"])).
    starts, st: s_fair_eval.stream() (window starts; (timestamps ns, N×3 rates)).
    k: S intrinsics (benchmark.K).
    Returns: the Geometry.
    """
    p = p if isinstance(p, dict) else vars(p)
    s = starts[case - 1]
    lo, hi = max(s - WINDOW[0], 0), min(s + WINDOW[1], len(st[0]))
    t0 = st[0][s]
    white = np.zeros((11, 3))
    if p["white"]:
        from gyrorestore.perturb import WHITE_MEAN, WHITE_STD

        w = float(p["white"])
        draw_ = np.random.default_rng(10 * case + draw).standard_normal((11, 3))
        white = np.asarray(WHITE_MEAN) * w + draw_ * np.asarray(WHITE_STD) * w
    noise, _ = supplement_corruption(11, np.random.default_rng(case + FAIR_SEED_OFFSET))
    f64 = lambda v: torch.as_tensor(np.asarray(v, np.float64))  # noqa: E731
    return Geometry(
        times=f64((st[0][lo:hi] - t0) * 1e-9), rates=f64(st[1][lo:hi]),
        frame=f64((st[0][s : s + 11] - t0) * 1e-9), white=f64(white), noise=f64(noise),
        t_d=f64(p["t_d"]), bias=f64(p["bias"]), ois=f64(p["ois"]), pivot=f64(p["pivot"]),
        focal=f64(p["focal"]), dr=f64(p.get("dr", (0.0, 0.0, 0.0))), k=f64(k),
        box=(int(box[0]), int(box[1])), count=int(count),
    )  # fmt: skip


def correction(pred: Tensor | None) -> dict[str, Tensor]:
    """recipe_head.to_correction without the detach: 10 SD-normalised outputs → physical units.

    pred: 10 RecipeNet outputs, or None (zero correction).
    Returns: {t_d, bias (3), log_ois, pivot (2), dr (3)} as float64 tensors.
    """
    # ponytail: CPU float64 (P ≤ ~200 3×3s); .cpu() keeps the graph, the caller moves the poses
    v = torch.zeros(10, dtype=torch.float64) if pred is None else pred.cpu().double()
    v = v * torch.tensor(SD, dtype=torch.float64)
    return {"t_d": v[0], "bias": v[1:4], "log_ois": v[4], "pivot": v[5:7], "dr": v[7:10]}


def so3_log(r: Tensor) -> Tensor:
    """... × 3 × 3 rotation → rotation vector (inverse of recipe.so3_exp), angle < π.

    Finite gradient at the identity (θ/sin θ by its series below sin² θ = 1e-12).
    # ponytail: no branch near π; the Slerp steps here are one gyro interval (≪ 1 rad).
    """
    axial = torch.stack((r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                         r[..., 1, 0] - r[..., 0, 1]), -1) / 2  # fmt: skip  # sin θ · axis
    cos = (r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    sin2 = axial.square().sum(-1)
    small = sin2 < 1e-12
    sin = torch.where(small, torch.ones_like(sin2), sin2).sqrt()
    factor = torch.where(small, 1 + sin2 / 6, torch.atan2(sin, cos) / sin)
    return axial * factor[..., None]


def _generator_rotation(angles: Tensor) -> Tensor:
    """The vendored compute_rotation_matrix: Rx(−x) Ry(−y) Rz(z), batched over ... × 3."""
    x, y, z = (-angles[..., 0], -angles[..., 1], angles[..., 2])
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    m = lambda *e: torch.stack(e, -1).unflatten(-1, (3, 3))  # noqa: E731
    rx = m(one, zero, zero, zero, x.cos(), -x.sin(), zero, x.sin(), x.cos())
    ry = m(y.cos(), zero, y.sin(), zero, one, zero, -y.sin(), zero, y.cos())
    rz = m(z.cos(), z.sin(), zero, -z.sin(), z.cos(), zero, zero, zero, one)  # the source's signs
    return rx @ ry @ rz


def _compose(steps: Tensor) -> Tensor:
    """2n step rotations → 2n + 1 knots, identity in the middle (the generator's composition)."""
    n = len(steps) // 2
    eye = torch.eye(3, dtype=steps.dtype, device=steps.device)
    pro, r = [], eye
    for i in range(n, 2 * n):
        r = steps[i] @ r
        pro.append(r)
    pre, r = [], eye
    for i in range(n - 1, -1, -1):
        r = r @ steps[i]
        pre.append(r.transpose(-1, -2))
    return torch.stack([*pre[::-1], eye, *pro])


def knots_cmf(frame: Tensor, rates: Tensor) -> Tensor:
    """The generator's 9 point-motion rotations (midpoint → time), 11 timestamps and 11×3 rates.

    Interval idx 0..9 (idx % 5 == 4 skipped) rotates by (r_i + (r_{i+1} − r_i)(idx % 5)/4) ·
    (t_{i+1} − t_i) · 10/8; knots are [R_pre4ᵀ … R_pre1ᵀ, I, R_pro1 … R_pro4]
    (motion_field.generate).
    """
    idx = torch.tensor([i for i in range(10) if i % 5 != 4], device=rates.device)
    frac = (idx % 5).to(rates)[:, None] / 4
    dt = (frame[1:] - frame[:-1])[idx, None] * (10 / 8)
    return _compose(_generator_rotation((rates[idx] + (rates[idx + 1] - rates[idx]) * frac) * dt))


def knots(frame: Tensor, rates: Tensor) -> Tensor:
    """R1, S's render rule: 81 rotations (identity at sample 5, mid-exposure) from 11 timestamps and
    11×3 rates. Rates linear ×8 per interval; each of the 80 steps rotates by its left-edge rate ·
    Δt_i / 8 through the generator's Euler map. 019 §32 timing fix."""
    j = torch.arange(8, dtype=rates.dtype, device=rates.device)[:, None] / 8
    rate = rates[:-1, None] + (rates[1:] - rates[:-1])[:, None] * j  # 10 × 8 × 3
    dt = (frame[1:] - frame[:-1])[:, None, None] / 8
    return _compose(_generator_rotation((rate * dt).reshape(-1, 3)))


def slerp(rotations: Tensor, count: int) -> Tensor:
    """scipy Slerp through K equally spaced knots at `count` equal steps: K×3×3 → count×3×3.

    Pose at u: R_j · exp(s · log(R_jᵀ R_{j+1})) (scipy's composition order).
    """
    n = len(rotations) - 1
    u = torch.linspace(0, 1, count, dtype=rotations.dtype, device=rotations.device) * n
    j = u.floor().long().clamp(max=n - 1)
    s = (u - j)[:, None]
    delta = so3_log(rotations[:-1].transpose(-1, -2) @ rotations[1:])
    return rotations[j] @ so3_exp(delta[j] * s)


def model_rates(g: Geometry, corr: dict[str, Tensor]) -> Tensor:
    """The 11×3 camera-frame rates H′ is built from: r27.model_rates on the corrected perturbation
    (perturb.corrected) at shifted_rates' times, plus fair_field's supplement noise."""
    raw = interp(g.times[None], g.rates[None], (g.frame + (g.t_d - corr["t_d"]))[None])[0]
    rates = raw + (g.bias - corr["bias"]) + g.white
    rates = rates @ (so3_exp(corr["dr"]).transpose(-1, -2) @ so3_exp(g.dr)).transpose(-1, -2)
    return rates / (g.ois * torch.exp(-corr["log_ois"])) + g.noise


def poses(g: Geometry, pred: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """The crop operator on H′: sampling homographies and trapezoid weights (float64).

    g: the record's Geometry.
    pred: 10 SD-normalised RecipeNet outputs (gradients flow back), or None (H itself).
    Returns: (P×3×3 homographies in the crop's pixel frame, P weights), as s30_table.crop_op's
        MotionBlur(homographies, weights) up to its float32 cast.
    """
    corr = correction(pred)
    rot = slerp(knots(g.frame, model_rates(g, corr)), g.count)
    k = g.k
    h = k @ rot.transpose(-1, -2) @ torch.linalg.inv(k)  # inv(K R K⁻¹): sampling direction
    k2 = k.clone()  # r27.pivot_focal on the residual pivot (always applied: identity at zero)
    k2[:2, :2] = k[:2, :2] * g.focal
    k2[:2, 2] = k[:2, 2] + (g.pivot - corr["pivot"])
    a = k2 @ torch.linalg.inv(k)
    h = a @ h @ torch.linalg.inv(a)
    top, left = g.box
    t = torch.eye(3, dtype=h.dtype, device=h.device)
    t_inv = t.clone()
    t[0, 2], t[1, 2], t_inv[0, 2], t_inv[1, 2] = left, top, -left, -top
    h = t_inv @ h @ t  # r1_train.crop_homographies
    w = torch.ones(g.count, dtype=h.dtype, device=h.device)
    w[[0, -1]] = 0.5
    return h, w / w.sum()
