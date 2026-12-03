"""019 §33 the gyro kernel as a confidence-weighted set, its PMA encoder and the restorer.

Each H/8 cell's kernel is the set of trajectory displacements d_j = H′_j p − p over an exposure
window extended by EXT gyro samples per side, each with mass m_j = w_j · P_j: w_j the knot's
trapezoid weight normalised to the exposure T, P_j = Φ((t_j − t₀)/ŝ) − Φ((t_j − t₁)/ŝ) the chance
the sample lies inside the true exposure given RecipeNet's t_d uncertainty ŝ. Σ m ≈ 1; ŝ → 0 gives
the exposure's indicator. Only t_d's uncertainty is in the mass (bias, OIS, pivot, dr are not).

Extension samples carry no GyroDeblurNet white noise or fair_field supplement noise (those draws
exist for the 11 exposure samples only); inside the exposure the knots equal hprime's.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gyrorestore import hprime
from gyrorestore.recipe import interp, so3_exp
from gyrorestore.recipe_head import BOUND, SD, RecipeHead


EXT = 10  # gyro samples added per side: 10 × 4.7577 ms = 47.6 ms ≥ 3·ŝ_max = 46.5 ms
S_MAX = 3.0  # ŝ cap in SD(t_d) units: 3 × 5.168 ms = 15.5 ms (019 §33 B1)
S_MIN = 0.01
STRIDE = 4  # knots per element: hprime.knots makes 8 per gyro interval → 2 elements per interval
CELL = 8  # set grid: one set per CELL×CELL pixels, tokens upsampled to GyroDeblurNet's H/2
MASS_MIN = 1e-6  # elements below it are padding


def extended_rates(g: hprime.Geometry, corr: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """hprime.model_rates over the extended window: (frame times 11 + 2·EXT, rates × 3)."""
    off = int(torch.nonzero(g.times == g.frame[0])[0])
    if off < EXT or off + 11 + EXT > len(g.times):
        raise ValueError("the gyro window lacks EXT samples around the exposure")
    frame = g.times[off - EXT : off + 11 + EXT]
    raw = interp(g.times[None], g.rates[None], (frame + (g.t_d - corr["t_d"]))[None])[0]
    pad = lambda v: F.pad(v, (0, 0, EXT, EXT))  # noqa: E731
    rates = raw + (g.bias - corr["bias"]) + pad(g.white)
    rates = rates @ (so3_exp(corr["dr"]).transpose(-1, -2) @ so3_exp(g.dr)).transpose(-1, -2)
    return frame, rates / (g.ois * torch.exp(-corr["log_ois"])) + pad(g.noise)


def mass(t: Tensor, t0: Tensor, t1: Tensor, s: Tensor) -> Tensor:
    """m_j = w_j · P_j on knot times t (uniform within each gyro interval)."""
    dt = torch.diff(t)
    w = torch.zeros_like(t)
    w[:-1] += dt / 2
    w[1:] += dt / 2
    w = w / (t1 - t0)
    phi = lambda x: 0.5 * (1 + torch.erf(x / math.sqrt(2)))  # noqa: E731
    return w * (phi((t - t0) / s) - phi((t - t1) / s))


def trajectory(g: hprime.Geometry, pred: Tensor, s_norm: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """One sample's extended trajectory: (J×3×3 crop homographies, J times normalised to the
    exposure (0 at t₀, 1 at t₁), J masses), float64, graph to pred and s_norm."""
    corr = hprime.correction(pred)
    frame, rates = extended_rates(g, corr)
    rot = hprime.knots(frame, rates)[::STRIDE]  # identity at the exposure's middle sample
    frac = torch.arange(8, dtype=frame.dtype, device=frame.device) / 8  # knots' 8 steps/interval
    steps = (frame[:-1, None] + (frame[1:] - frame[:-1])[:, None] * frac).flatten()
    t = torch.cat([steps, frame[-1:]])[::STRIDE]
    t0, t1 = g.frame[0], g.frame[-1]
    s = s_norm.cpu().double() * SD[0]
    return crop_homographies(g, rot, corr), (t - t0) / (t1 - t0), mass(t, t0, t1, s)


def crop_homographies(g: hprime.Geometry, rot: Tensor, corr: dict[str, Tensor]) -> Tensor:
    """hprime.poses' tail on any rotations (P×3×3): sampling homographies in the crop's pixel
    frame with the residual pivot/focal error. A copy, so hprime (pinned by audited gate scripts)
    stays byte-identical; test_kernel_set checks it against hprime.poses."""
    k = g.k
    h = k @ rot.transpose(-1, -2) @ torch.linalg.inv(k)
    k2 = k.clone()
    k2[:2, :2] = k[:2, :2] * g.focal
    k2[:2, 2] = k[:2, 2] + (g.pivot - corr["pivot"])
    a = k2 @ torch.linalg.inv(k)
    h = a @ h @ torch.linalg.inv(a)
    top, left = g.box
    t = torch.eye(3, dtype=h.dtype, device=h.device)
    t_inv = t.clone()
    t[0, 2], t[1, 2], t_inv[0, 2], t_inv[1, 2] = left, top, -left, -top
    return t_inv @ h @ t


class UncertainRecipeHead(RecipeHead):
    """RecipeHead + a zero-initialised raw log-scale of its own t_d error (scale_from). A subclass,
    so recipe_head (pinned) is unchanged; its state dict adds only scale.*."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scale = nn.Linear(self.out.in_features, 1)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def with_scale(self, inputs: Tensor, sigma_n: Tensor, gyro: Tensor) -> tuple[Tensor, Tensor]:
        """(RecipeHead.forward's 10 bounded outputs, the raw t_d scale B)."""
        x = inputs.float()
        x = torch.cat([x[:, :6], torch.log1p(x[:, 6:7].clamp_min(0)) / 5, x[:, 7:]], 1)
        s = torch.log(sigma_n.float().clamp_min(1e-4)).view(-1, 1, 1, 1) / 5
        x = torch.cat([x, s.expand(-1, 1, *x.shape[-2:])], 1)
        g = gyro.float()
        mu, sd = g.mean(-1, keepdim=True), g.std(-1, keepdim=True).clamp_min(1e-6)
        g = torch.cat([(g - mu) / sd, mu.expand_as(g), sd.log().expand_as(g)], 1)
        h = self.head(torch.cat([self.image(x).mean((2, 3)), self.gyro(g).mean(-1)], 1))
        return BOUND * torch.tanh(self.out(h) / BOUND), self.scale(h)[:, 0]


def cell_sets(h: Tensor, shape: tuple[int, int]) -> Tensor:
    """Displacements d_j(p) = H_j p − p at each cell centre, row-major over the (H/CELL)×(W/CELL)
    grid of an H×W image (a window or the full frame): N × J × 2 (px)."""
    rows, cols = (torch.arange(CELL / 2 - 0.5, n, CELL, dtype=h.dtype, device=h.device)
                  for n in shape)  # fmt: skip
    ys, xs = torch.meshgrid(rows, cols, indexing="ij")
    p = torch.stack([xs.ravel(), ys.ravel(), torch.ones_like(xs.ravel())])
    q = h @ p  # J × 3 × N
    return (q[:, :2] / q[:, 2:] - p[:2]).permute(2, 0, 1)


class KernelSetEncoder(nn.Module):
    """Per cell: φ = [Fourier(d) ⊕ MLP(d, t)] → SAB → PMA(k seeds, logit bias log m) → tokens."""

    def __init__(self, dim: int = 32, heads: int = 2, seeds: int = 4, out: int = 64,
                 freqs: int = 16, scale: float = 0.1, seed: int = 0) -> None:  # fmt: skip
        """freqs: 2-D Gaussian Fourier frequencies (cycles/px, std `scale`; fixed, seeded)."""
        from ._vendor.psistar.set_pooling import PMA
        from ._vendor.psistar.set_transformer import SAB

        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("omega", torch.randn(freqs, 2, generator=gen) * scale)
        self.embed = nn.Sequential(nn.Linear(2 * freqs + 3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.sab = SAB(dim, heads, dropout=0.0)
        self.pma = PMA(dim=dim, num_heads=heads, num_outputs=seeds, dropout=0.0)
        self.proj = nn.Conv2d(seeds * dim, out, 1)
        self.heads, self.seeds = heads, seeds

    def forward(self, d: Tensor, t: Tensor, m: Tensor, grid: tuple[int, int]) -> Tensor:
        """d: B×N×J×2 displacements on a grid (rows, cols) of N cells; t: B×J times; m: B×J
        masses → B×out×rows×cols tokens."""
        b, n, j, _ = d.shape
        ang = 2 * math.pi * d @ self.omega.T
        tt = t[:, None, :, None].expand(b, n, j, 1)
        x = self.embed(torch.cat([ang.sin(), ang.cos(), d / 32, tt], -1)).reshape(b * n, j, -1)
        pad = (m < MASS_MIN)[:, None].expand(b, n, j).reshape(b * n, j)
        bias = m.clamp_min(MASS_MIN).log()[:, None, None].expand(b, n, self.heads * self.seeds, j)
        bias = bias.reshape(b * n * self.heads, self.seeds, j).to(x.dtype)
        tokens = self.pma(self.sab(x, pad), key_padding_mask=pad, attention_bias=bias)
        tokens = tokens.reshape(b, *grid, -1).permute(0, 3, 1, 2)
        return self.proj(tokens)


class KAM(nn.Module):
    """x ⊙ (1 + tanh(conv[x, tokens])), conv zero-initialised: the identity at init."""

    def __init__(self, channels: int, tokens: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels + tokens, channels, 3, padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: Tensor, tokens: Tensor) -> Tensor:
        t = F.interpolate(tokens, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * (1 + torch.tanh(self.conv(torch.cat([x, t], 1))))


class KernelSetRestorer(nn.Module):
    """GyroDeblurNet's architecture fed the set tokens without editing its verified source: forward
    hooks add Δ(tokens) to intro_gyro's output and apply a KAM after each decoder level.

    Arm B: the published weights, frozen (eval, fp32), the B6-fair field as its usual input; Δ's
    last layer and the KAMs zero-initialised, so step 0 is GyroDeblurNet. Arm A: the same
    architecture from a seeded random init, trained, its field input zero.
    """

    def __init__(self, backbone: nn.Module, frozen: bool, tokens: int = 64) -> None:
        super().__init__()
        self.backbone, self.frozen = backbone, frozen
        if frozen:
            self.backbone.eval().requires_grad_(False)
        self.delta = nn.Sequential(nn.Conv2d(tokens, 64, 1), nn.GELU(), nn.Conv2d(64, 64, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        chans = [blk[0].conv1.in_channels for blk in backbone.decoders]
        self.kams = nn.ModuleList(KAM(c, tokens) for c in chans)
        self._tokens: Tensor | None = None
        backbone.intro_gyro.register_forward_hook(self._add_delta)
        for i, dec in enumerate(backbone.decoders):
            dec.register_forward_hook(lambda _m, _i, out, i=i: self.kams[i](out, self._tokens))

    def _add_delta(self, _m: nn.Module, _i: tuple, out: Tensor) -> Tensor:
        t = F.interpolate(self._tokens, size=out.shape[-2:], mode="bilinear", align_corners=False)
        return out + self.delta(t)

    def train(self, mode: bool = True) -> KernelSetRestorer:
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, y: Tensor, field: Tensor, tokens: Tensor) -> Tensor:
        """y: B×3×S×S; field: B×16×S/2×S/2 (zeros in arm A); tokens: B×C×S/CELL×S/CELL."""
        self._tokens = tokens
        try:
            return self.backbone(y, field, field, 100)  # epoch ≥ 100: α = 1, the field as given
        finally:
            self._tokens = None


def scale_from(raw: Tensor) -> Tensor:
    """ŝ in SD(t_d) units, in (S_MIN, S_MAX); raw = 0 gives 1 SD."""
    return S_MIN + (S_MAX - S_MIN) * torch.sigmoid(raw + math.log((1 - S_MIN) / (S_MAX - 1)))


def fair_field(g: hprime.Geometry, case: int, top: int, left: int, size: int | tuple,
               pred: Tensor | None = None) -> Tensor:  # fmt: skip
    """GyroDeblurNet's B6-fair input field (s_fair_eval.fair_field: the uncorrected model rates +
    the case's supplement noise, the generator's 9 knots, its centre shift) on the size² window at
    (top, left) of the 720×1280 frame: 16 × size/2 × size/2, motion_field.encode on the sub-grid.
    top and left must be even (the released field lives on the frame's even pixels).
    pred (019 §34): 10 SD-normalised corrections on the rates (t_d, bias, OIS gain, dr; the field
    has no pivot), e.g. RecipeNet's or the true labels; None is the uncorrected B6-fair field."""
    import numpy as np

    from gyrorestore.motion_field import generate
    from gyrorestore.recipe import centre_shift, supplement_corruption

    rates = hprime.model_rates(g, hprime.correction(pred)).detach().numpy()
    t_ns = np.round(g.frame.numpy() * 1e9).astype(np.int64)
    _, shift = supplement_corruption(11, np.random.default_rng(case + hprime.FAIR_SEED_OFFSET))
    poses = centre_shift(generate(t_ns, rates, g.k.numpy(), (720, 1280)).point_homographies, shift)
    return _encode_window(poses, top, left, size)


def clean_field(g: hprime.Geometry, top: int, left: int, size: int | tuple) -> Tensor:
    """GyroDeblurNet's clean-gyro field (the generator on the raw rates at the frame's samples: no
    t_d, bias, noise or centre shift) on the window; the curriculum's α = 0 end."""
    import numpy as np

    from gyrorestore.motion_field import generate

    raw = interp(g.times[None], g.rates[None], g.frame[None])[0].numpy()
    t_ns = np.round(g.frame.numpy() * 1e9).astype(np.int64)
    return _encode_window(generate(t_ns, raw, g.k.numpy(), (720, 1280)).point_homographies,
                          top, left, size)  # fmt: skip


def _rotation(a: Tensor) -> Tensor:
    """The vendored generator's compute_rotation_matrix: Rx(−a_x) Ry(−a_y) Rz(a_z), batched."""
    one, zero = torch.ones_like(a[:, 0]), torch.zeros_like(a[:, 0])
    cx, sx = torch.cos(-a[:, 0]), torch.sin(-a[:, 0])
    cy, sy = torch.cos(-a[:, 1]), torch.sin(-a[:, 1])
    cz, sz = torch.cos(a[:, 2]), torch.sin(a[:, 2])
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).view(-1, 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).view(-1, 3, 3)
    rz = torch.stack([cz, sz, zero, -sz, cz, zero, zero, zero, one], -1).view(-1, 3, 3)
    return rx @ ry @ rz


def native_field(g: hprime.Geometry, case: int | None, top: int, left: int, size: int | tuple,
                 pred: Tensor | None = None) -> Tensor:  # fmt: skip
    """019 §34 arm C: fair_field in torch, differentiable in pred (float64 on the CPU): the
    vendored generator's 8 rotations (rates interpolated 2 steps per interval, × 10/8 of each
    interval), chained from the exposure middle into 9 point homographies, the case's centre
    shift, encoded on the window. Equals fair_field (test_s34)."""
    import numpy as np

    from gyrorestore.recipe import supplement_corruption

    rates = hprime.model_rates(g, hprime.correction(pred))
    t_ns = torch.round(g.frame * 1e9)
    dt = (t_ns[1:] - t_ns[:-1]) * (10 / 8) * 1e-9
    idx = [i for i in range(10) if i % 5 != 4]
    step = torch.tensor([2 * (i % 5) for i in idx], dtype=rates.dtype)[:, None] / 8
    ang = (rates[idx] + (rates[[i + 1 for i in idx]] - rates[idx]) * step) * dt[idx, None]
    rot = _rotation(ang)
    k = g.k
    k_inv = torch.linalg.inv(k)
    eye = torch.eye(3, dtype=rates.dtype)
    pro, r = [], eye
    for i in range(4, 8):
        r = rot[i] @ r
        pro.append(k @ r @ k_inv)
    pre, r = [], eye
    for i in range(3, -1, -1):
        r = r @ rot[i]
        pre.append(k @ r @ k_inv)
    poses = torch.stack([*[torch.linalg.inv(h) for h in pre[::-1]], eye, *pro])  # = generate's
    if case is not None:  # the synthetic supplement's centre shift; a real frame has none
        _, shift = supplement_corruption(11, np.random.default_rng(case + hprime.FAIR_SEED_OFFSET))
        t = torch.tensor([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]], dtype=rates.dtype)
        poses = t @ poses @ torch.linalg.inv(t)
    if top % 2 or left % 2:
        raise ValueError("the field window needs an even (top, left)")
    h, w = (size, size) if isinstance(size, int) else size
    ys, xs = torch.meshgrid(
        torch.arange(top, top + h, 2, dtype=rates.dtype),
        torch.arange(left, left + w, 2, dtype=rates.dtype),
        indexing="ij",
    )
    src = torch.stack([xs, ys, torch.ones_like(xs)], -1)
    moved = torch.einsum("kij,hwj->khwi", poses, src)
    points = moved[..., :2] / moved[..., 2:]
    field = torch.cat([points[i + 1] - points[i] for i in range(8)], -1)
    return field.permute(2, 0, 1).float()


def _encode_window(poses, top: int, left: int, size: int | tuple) -> Tensor:
    """motion_field.encode on the window's sub-grid of the frame's even pixels: 16 × h/2 × w/2
    for size = h (square) or (h, w); (0, 0, (720, 1280)) is the released full-frame field."""
    import numpy as np

    if top % 2 or left % 2:
        raise ValueError("the field window needs an even (top, left)")
    h, w = (size, size) if isinstance(size, int) else size
    y, x = np.mgrid[top : top + h : 2, left : left + w : 2]
    source = np.stack((x, y, np.ones_like(x)), -1).astype(np.float64)
    moved = np.einsum("kij,hwj->khwi", poses, source)
    points = moved[..., :2] / moved[..., 2:]
    field = np.concatenate([points[k + 1] - points[k] for k in range(8)], -1).astype(np.float32)
    return torch.from_numpy(field).permute(2, 0, 1).contiguous()
