"""Protocol 016: a network that writes H's recipe from the IMU, and its batched physics.

The network reads a 128-step IMU window and outputs a bounded gyro correction on that grid.
Physics, not learned: the correction is interpolated to the raw IMU sample times, added to
the measured rates and integrated exactly as geometry.exposure_homographies integrates, so
a zero correction reproduces the analytic H. Translation and the exposure profile are
frozen in the POC (016 §2: w = 0, box profile), so neither appears here.

Training renders with grid_sample, which has no MPS backward in torch 2.10: training runs
on CUDA (or CPU), and on MPS it fails loudly when PYTORCH_ENABLE_MPS_FALLBACK is unset.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GRID, MARGIN, DELTA_MAX = 128, 0.2, 0.65  # 016 §2
KINDS = ("noise", "bias", "offset", "axis", "scale")  # 016 §5 corruption types


def so3_exp(vector: Tensor) -> Tensor:
    """Batched geometry.rotation_vector: ... x 3 -> ... x 3 x 3, same small-angle branch."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    squared = vector.square().sum(-1)[..., None, None]
    angle = squared.clamp_min(1e-6).sqrt()
    small = squared < 1e-6
    sine = torch.where(small, 1 - squared / 6 + squared.square() / 120, angle.sin() / angle)
    cosine = torch.where(
        small,
        0.5 - squared / 24 + squared.square() / 720,
        0.5 * torch.sinc(angle / (2 * torch.pi)).square(),
    )
    eye = torch.eye(3, dtype=vector.dtype, device=vector.device)
    return eye + sine * skew + cosine * (skew @ skew)


def interp(times: Tensor, values: Tensor, query: Tensor) -> Tensor:
    """Batched linear interpolation held constant past the ends: B x M, B x M x C, B x N."""
    index = torch.searchsorted(times, query.contiguous()).clamp(1, times.shape[1] - 1)
    t0, t1 = times.gather(1, index - 1), times.gather(1, index)
    alpha = ((query - t0) / (t1 - t0)).clamp(0, 1)[..., None]
    pick = lambda i: values.gather(1, i[..., None].expand(-1, -1, values.shape[-1]))  # noqa: E731
    v0 = pick(index - 1)
    return v0 + alpha * (pick(index) - v0)


def homographies(
    times: Tensor, rates: Tensor, intrinsics: Tensor, start: Tensor, end: Tensor, count: Tensor
) -> tuple[Tensor, Tensor]:
    """Batched geometry.exposure_homographies (no nuisance, no translation).

    times B x N (increasing, bracketing [start, end]), camera-frame rates B x N x 3,
    intrinsics 3 x 3 or B x 3 x 3, start/end B, count B (odd pose counts). Returns
    B x Qmax x 3 x 3 homographies and B x Qmax trapezoid weights; poses past an item's
    count repeat its exposure end with weight zero.
    """
    batch, samples = times.shape
    steps = so3_exp((rates[:, :-1] + rates[:, 1:]) * (times[:, 1:] - times[:, :-1])[..., None] / 2)
    poses = [torch.eye(3, dtype=times.dtype, device=times.device).expand(batch, 3, 3)]
    for i in range(samples - 1):  # IMU intervals (about 11), not poses
        poses.append(poses[-1] @ steps[:, i])
    poses = torch.stack(poses, 1)

    def pose_at(value):
        index = torch.searchsorted(times, value.contiguous(), right=True).clamp(1, samples - 1) - 1
        t0, t1 = times.gather(1, index), times.gather(1, index + 1)
        pick = lambda i: rates.gather(1, i[..., None].expand(-1, -1, 3))  # noqa: E731
        r0, r1 = pick(index), pick(index + 1)
        dt = (value - t0)[..., None]
        slope = (r1 - r0) / (t1 - t0)[..., None]
        base = poses.gather(1, index[..., None, None].expand(-1, -1, 3, 3))
        return base @ so3_exp(r0 * dt + slope * dt.square() / 2)

    width = int(count.max())
    j = torch.arange(width, device=times.device)
    fraction = (j / (count[:, None] - 1)).clamp(max=1).to(times.dtype)
    query = start[:, None] + (end - start)[:, None] * fraction
    reference = pose_at(((start + end) / 2)[:, None])
    relative = reference.transpose(-1, -2) @ pose_at(query)
    k = intrinsics if intrinsics.ndim == 3 else intrinsics.expand(batch, 3, 3)
    h = k[:, None] @ relative @ torch.linalg.inv(k)[:, None]
    weights = (j < count[:, None]).to(times.dtype)
    weights[:, 0] = 0.5
    weights.scatter_(1, (count - 1)[:, None], 0.5)
    return h, weights / weights.sum(1, keepdim=True)


def pose_counts(
    times, rates, intrinsics, start, end, shape, *, spacing=2.0, quantile=0.95, minimum=9,
    probe=65, grid=9,
) -> Tensor:  # fmt: skip
    """Batched geometry.pose_count (same lattice, quantile and rounding)."""
    probes = torch.full_like(start, probe, dtype=torch.long)
    h, _ = homographies(times, rates, intrinsics, start, end, probes)
    rows, cols = shape
    y, x = torch.meshgrid(
        torch.linspace(0, rows - 1, grid, dtype=times.dtype, device=times.device),
        torch.linspace(0, cols - 1, grid, dtype=times.dtype, device=times.device),
        indexing="ij",
    )
    points = torch.stack((x.ravel(), y.ravel(), torch.ones_like(x.ravel())))
    projected = h @ points
    path = projected[:, :, :2] / projected[:, :, 2:]
    swept = (path[:, 1:] - path[:, :-1]).norm(dim=2).sum(1)
    count = (torch.quantile(swept, quantile, dim=1) / spacing).round().long() + 1
    count = count.clamp_min(minimum)
    return count + 1 - count % 2


def render(image: Tensor, homographies: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """MotionBlur.forward for a batch, by one grid_sample over the Q stacked pose grids.

    image B x C x h x w; homographies B x Q x 3 x 3 in this image's pixel frame (fp64 is
    kept until the grid); weights B x Q. Returns the unmasked blur B x C x h x w and the
    full-exposure mask B x h x w (every positive-weight pose in front and inside).
    """
    batch, _, rows, cols = image.shape
    y, x = torch.meshgrid(
        torch.arange(rows, device=image.device),
        torch.arange(cols, device=image.device),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1).to(homographies)
    points = homographies @ pixels  # B x Q x 3 x hw
    front = points[:, :, 2] > 1e-8
    depth = torch.where(front, points[:, :, 2], torch.ones_like(points[:, :, 2]))
    u, v = points[:, :, 0] / depth, points[:, :, 1] / depth
    inside = front & (u >= 0) & (u <= cols - 1) & (v >= 0) & (v <= rows - 1)
    far = torch.full_like(u, 2.0)  # behind the camera: outside the grid, never NaN
    grid = torch.stack(
        (torch.where(front, 2 * u / (cols - 1) - 1, far),
         torch.where(front, 2 * v / (rows - 1) - 1, far)), -1,
    ).to(image.dtype)  # fmt: skip
    queries = homographies.shape[1]
    sampled = F.grid_sample(
        image, grid.reshape(batch, queries * rows, cols, 2),
        mode="bilinear", padding_mode="zeros", align_corners=True,
    ).unflatten(2, (queries, rows))  # fmt: skip
    blurred = (sampled * weights.to(image.dtype)[:, None, :, None, None]).sum(2)
    mask = (inside | (weights[..., None] <= 0)).all(1).reshape(batch, rows, cols)
    return blurred, mask


def crop_intrinsics(intrinsics: Tensor, offset: Tensor) -> Tensor:
    """E3: a crop at (x, y) offset shifts the principal point; B x 3 x 3."""
    k = intrinsics.expand(len(offset), 3, 3).clone()
    k[:, :2, 2] -= offset.to(k)
    return k


def draw_corruption(batch, samples, strength=1.0, *, kinds=KINDS, generator=None):
    """016 §5 draws (float64, CPU): every kind's maximum scaled by `strength` (the ramp)."""
    on = {kind: strength * float(kind in kinds) for kind in KINDS}
    u = lambda *s: torch.rand(*s, generator=generator, dtype=torch.float64)  # noqa: E731
    n = lambda *s: torch.randn(*s, generator=generator, dtype=torch.float64)  # noqa: E731
    axis = n(batch, 3)
    axis = axis / axis.norm(dim=1, keepdim=True)
    angle = u(batch, 1) * math.radians(1) * on["axis"]
    return {
        "noise": u(batch, 1, 1) * 0.02 * on["noise"] * n(batch, samples, 3),
        "bias": (2 * u(batch, 1, 3) - 1) * 0.05 * on["bias"],
        "offset": (2 * u(batch, 1) - 1) * 0.005 * on["offset"],
        "rotation": so3_exp(axis * angle),
        "scale": (2 * u(batch, 1, 1) - 1) * 0.03 * on["scale"],
    }


def corrupt(times: Tensor, clean: Tensor, draw: dict) -> Tensor:
    """Measured rates: (1 + scale) R_axis clean(t + offset) + bias + white noise."""
    d = {k: v.to(clean) for k, v in draw.items()}
    shifted = interp(times, clean, times + d["offset"])
    return (1 + d["scale"]) * shifted @ d["rotation"].transpose(-1, -2) + d["bias"] + d["noise"]


class _Block(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        conv = lambda: nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation)  # noqa: E731
        self.body = nn.Sequential(
            nn.GroupNorm(8, width), nn.GELU(), conv(), nn.GroupNorm(8, width), nn.GELU(), conv()
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class RecipeNet(nn.Module):
    """016 §2: per-value tokens f(z, mu, log sigma, t) + e_c, a FiLM-conditioned dilated
    1-D conv encoder, and a zero-initialised bounded rotation head (about 1.1 M params)."""

    def __init__(self, *, channels=6, token=32, width=128, meta=5, dilations=(1, 2, 4, 8, 1, 2)):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(4, token), nn.GELU(), nn.Linear(token, token))
        self.channel = nn.Parameter(torch.randn(channels, token) * 0.02)
        self.missing = nn.Parameter(torch.zeros(token))
        self.stem = nn.Conv1d(channels * token, width, 5, padding=2)
        self.film = nn.Linear(meta, 2 * width)
        self.blocks = nn.Sequential(*(_Block(width, d) for d in dilations))
        self.head = nn.Conv1d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, imu: Tensor, present: Tensor, time: Tensor, meta: Tensor) -> Tensor:
        """imu B x 6 x T, present B x 6 (bool), time T in [-0.2, 1.2], meta B x 5 ->
        delta omega B x 3 x T (rad/s, |.| < 0.65)."""
        mu = imu.mean(-1, keepdim=True)
        sigma = imu.std(-1, keepdim=True).clamp_min(1e-6)
        features = torch.stack(
            ((imu - mu) / sigma, mu.expand_as(imu), sigma.log().expand_as(imu),
             time.expand_as(imu)), -1,
        )  # fmt: skip
        tokens = torch.where(present[..., None, None], self.token(features), self.missing)
        tokens = tokens + self.channel[:, None]
        h = self.stem(tokens.permute(0, 1, 3, 2).flatten(1, 2))
        scale, shift = self.film(meta).chunk(2, -1)
        h = self.blocks(h * (1 + scale[..., None]) + shift[..., None])
        return DELTA_MAX * torch.tanh(self.head(h))


def grid_times(start: Tensor, end: Tensor) -> tuple[Tensor, Tensor]:
    """The normalised grid t in [-0.2, 1.2] (T) and its absolute times (B x T)."""
    t = torch.linspace(-MARGIN, 1 + MARGIN, GRID, dtype=start.dtype, device=start.device)
    return t, start[:, None] + (end - start)[:, None] * t


# 019 §10 (c): B6's own input corruption on S (supplement S2 Eq. 3 plus a rotation-centre shift),
# validated against the released test fields in 019 §10 (a') (reports/shift-model-check.json).
EQ3_MEAN = (-0.00005643153, -0.00006369004, 0.00021379517)  # rad/s, Galaxy S22 x, y, z
EQ3_STD = (0.0008631607, 0.0015023947, 0.0007655643)
CENTRE_SHIFT_PX = 500.0


def supplement_corruption(samples, rng):
    """(gyro noise samples x 3, centre shift 2) from a numpy Generator, noise drawn first.

    The noise draw is the exact call (a') simulated: rng.normal(EQ3_MEAN, EQ3_STD, (n, 3)).
    """
    import numpy as np

    noise = rng.normal(np.array(EQ3_MEAN), np.array(EQ3_STD), (samples, 3))
    shift = rng.uniform(-CENTRE_SHIFT_PX, CENTRE_SHIFT_PX, 2)
    return noise, shift


def centre_shift(homographies, shift):
    """Rotation about the principal point + shift: T_d H T_-d for every pose (any direction)."""
    import numpy as np

    t = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]])
    t_inv = np.array([[1, 0, -shift[0]], [0, 1, -shift[1]], [0, 0, 1.0]])
    return np.stack([t @ h @ t_inv for h in np.asarray(homographies, dtype=np.float64)])
