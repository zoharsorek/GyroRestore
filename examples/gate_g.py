#!/usr/bin/env python3
"""Protocol 015 gate G: oracle upper bound of session calibration + per-frame translation.

PROTOCOL: 015 section 4 (tag freeze-015) and its Amendment 1, implemented here before any
G output exists. Per video (session) and frame:

  H_A2      exposure_homographies over the frame's exposure window [first start, last
            end] with V1's camera conventions (benchmark.V1_*), ideal nuisance, w = 0;
            pose count from geometry.pose_count on the full frame. Its count N and its
            full-exposure valid mask are FROZEN for everything below. V1 has no light
            mask, so the data-term support is that valid mask (002 A2).
  Oracle    fit theta_s = [t_d, b_xyz, dr_xyz] per video and w per frame against the
            ground-truth sharp image, minimising the forward floor
            sum ||M (H_theta x_gt - y)||^2 over the video's frames. First a 1-D t_d grid
            (+-20 ms, 1 ms) with everything else at zero, then Adam on all parameters in
            015's scaled units (t_d 1 ms, b 0.013 rad/s, dr 0.5 deg, w 1 px of edge drift
            over the exposure) with t_d kept within +-1 ms of the grid optimum.
            Parameters held by the identifiability rule (015 section 3) stay at zero.
  DPIR      colour DRUNet (002 D2), 8 stages, CG cap 300, rtol 1e-5, blind sigma
            (pnp.blind_sigma over the support), once with H_A2 and once with H_oracle;
            the same support mask in both arms.
  Score     the V1 evaluator (benchmark.gyrodvd_metrics) on sRGB bytes (output ** (1/2.2),
            rounded), averaged per video. Gain = oracle - A2.
  Rule      PASS iff the mean video gain >= 0.30 dB AND the one-sided 95 % lower bound
            > 0 by BOTH a percentile bootstrap (10,000 draws, seed 0) and a t-interval on
            the video means. Also reported: the floor reduction from theta_s alone, w
            alone and both, and the A2 floor and PSNR as the reference.

--smoke: engineering only (user authorization of 10 October 2026). Runs the named frames,
uses the placeholders it is given (labelled in the output), never computes or prints a
PSNR or a floor value, and reports only convergence, failures and seconds per stage.

    uv run --frozen python examples/gate_g.py --smoke --video DIR --frames 10 50 \\
        --drunet /path/to/drunet_color.pth --device cuda
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.utils.checkpoint import checkpoint

from gyrorestore import perturb
from gyrorestore.benchmark import (
    V1_CAMERA_FROM_IMU,
    V1_GAMMA,
    V1_K,
    gyrodvd_metrics,
    read_gyrodvd_frame,
)
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp

GRID_MS = range(-20, 21)
SCALE = {"t_d": 1e-3, "b": 0.013, "dr": math.radians(0.5)}
ADAM_STEPS, ADAM_LR, MARGIN_DB, DRAWS = 60, 0.05, 0.30, 10_000
CACHE = None  # stencil-cache limit (entries); --cache-entries raises it on large GPUs


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class Frame:
    """One blurry/sharp pair with its frozen A2 pose count and support."""

    def __init__(self, video, index, device):
        data = read_gyrodvd_frame(video, index)
        self.name, self.device = data["name"], device
        self.times = torch.tensor(data["times"], dtype=torch.float64)
        self.rates = torch.tensor(data["rates"], dtype=torch.float64)
        self.start, self.end = data["start"], data["end"]
        self.k = torch.tensor(V1_K, dtype=torch.float64)
        self.align = torch.tensor(V1_CAMERA_FROM_IMU, dtype=torch.float64)
        self.shape = data["blur"].shape[:2]
        self.y_np = data["blur"]
        self.y = torch.from_numpy(data["blur"]).permute(2, 0, 1).contiguous().to(device)
        self.x = torch.from_numpy(data["sharp"]).permute(2, 0, 1).contiguous().to(device)
        self.poses = pose_count(self.times, self.rates, self.k, self.start, self.end,
                                self.shape, camera_from_imu=self.align)  # fmt: skip
        self.mask = self.operator(torch.zeros(7, dtype=torch.float64), None).mask

    def homographies(self, nuisance, w):
        return exposure_homographies(
            self.times, self.rates, self.k, self.start, self.end, samples=self.poses,
            camera_from_imu=self.align, nuisance=nuisance, translation=w,
        )  # fmt: skip

    def operator(self, nuisance, w, mask=None):
        h, weights = self.homographies(nuisance, w)
        return MotionBlur(h.float().to(self.device), weights.float().to(self.device),
                          self.shape, mask=mask, cache_entries=CACHE)  # fmt: skip

    def corrected_operator(self, corr, nuisance, mask=None, pivot_scale=1.0):
        """§31: operator(nuisance, None) after RecipeNet's correction (perturb.geometry_correction;
        pose count kept at the frame's A2 count). A zero correction is operator() exactly."""
        rates, k, phi = perturb.geometry_correction(self.rates, self.k, self.align, corr, nuisance,
                                                    pivot_scale)  # fmt: skip
        h, weights = exposure_homographies(
            self.times, rates, k, self.start, self.end, samples=self.poses,
            camera_from_imu=self.align, nuisance=phi,
        )  # fmt: skip
        return MotionBlur(h.float().to(self.device), weights.float().to(self.device),
                          self.shape, mask=mask, cache_entries=CACHE)  # fmt: skip

    def floor(self, nuisance, w):
        """||M (H x_gt - y)||^2 / |M|; per-pose checkpointing keeps memory flat."""
        op = self.operator(nuisance, w, self.mask)
        if not torch.is_grad_enabled():  # grid: fixed poses, cached path
            residual = op.forward(self.x) - self.y * self.mask
            return residual.square().sum() / (3 * self.mask.sum())
        flat, total = self.x.flatten(1), torch.zeros_like(self.x.flatten(1))

        def sample(pose, weight, image):
            indices, coefficients, _ = op._stencil(pose)
            return weight * (image[:, indices] * coefficients).sum(1)

        for pose, weight in zip(op.homographies, op.weights, strict=True):
            total = total + checkpoint(sample, pose, weight, flat, use_reentrant=False)
        residual = (total.reshape_as(self.x) - self.y) * self.mask
        return residual.square().sum() / (3 * self.mask.sum())


def unpack(params, w_scale):
    """Scaled parameter vector -> physical (nuisance per video, w per frame)."""
    t_d = params["t_d"] * SCALE["t_d"]
    nuisance = torch.cat([t_d[None], params["b"] * SCALE["b"], params["dr"] * SCALE["dr"]])
    return nuisance, [w * s for w, s in zip(params["w"], w_scale, strict=True)]


def fit_video(frames, held):
    """Oracle fit of theta_s and every frame's w; returns physical values and diagnostics."""
    zero = torch.zeros(7, dtype=torch.float64)
    grid = []
    with torch.no_grad():
        for ms in GRID_MS:
            nuisance = zero.clone()
            nuisance[0] = ms * 1e-3
            grid.append(float(sum(f.floor(nuisance, None) for f in frames)))
    best_ms = list(GRID_MS)[int(np.argmin(grid))]
    print("grid done", flush=True)
    # w scale: 1 px of edge drift over the exposure, w * T * f ~ 1 px.
    w_scale = [1 / ((f.end - f.start) * float(f.k[0, 0])) for f in frames]
    params = {
        "t_d": torch.tensor(
            0.0 if "t_d" in held else float(best_ms), dtype=torch.float64, requires_grad=True
        ),
        "b": torch.zeros(3, dtype=torch.float64, requires_grad=True),
        "dr": torch.zeros(3, dtype=torch.float64, requires_grad=True),
        "w": [torch.zeros(3, dtype=torch.float64, requires_grad=True) for _ in frames],
    }
    trainable = [p for key, p in params.items() if key != "w" and key not in held]
    if "w" not in held:
        trainable += params["w"]
    optimizer = torch.optim.Adam(trainable, lr=ADAM_LR)
    losses = []
    for _ in range(ADAM_STEPS):
        nuisance, ws = unpack(params, w_scale)
        loss = sum(f.floor(nuisance, w) for f, w in zip(frames, ws, strict=True))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            params["t_d"].clamp_(best_ms - 1.0, best_ms + 1.0)
        losses.append(float(loss))
        if len(losses) % 10 == 0:
            print("adam step", len(losses), flush=True)
    nuisance, ws = unpack(params, w_scale)
    tail = losses[-10:]
    return [x.detach() for x in (nuisance, *ws)], {
        "grid_best_ms": best_ms,
        "loss_decreased": losses[-1] < losses[0],
        "converged": (max(tail) - min(tail)) <= 1e-3 * abs(tail[-1]),
        "steps": ADAM_STEPS,
        "losses": losses,
        "grid": grid,
    }


def restore(frame, nuisance, w, drunet):
    op = frame.operator(nuisance, w, frame.mask)
    support = frame.mask.cpu().numpy()
    sigma = blind_sigma(frame.y_np, support)
    mask3 = frame.mask[None].expand(3, -1, -1)
    result = restore_pnp(frame.y, op.forward, op.adjoint, lambda x, s: denoise(drunet, x, s),
                         noise_sigma=sigma, mask=mask3)  # fmt: skip
    return result.image, sum(not r.converged for r in result.solves)


def srgb_bytes(image):
    """Linear portrait CHW -> portrait HWC sRGB bytes, as the release stores outputs."""
    encoded = image.detach().cpu().clamp(0, 1) ** (1 / V1_GAMMA)
    return (encoded.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def stored_reference(video, index):
    from PIL import Image

    path = next(listing(Path(video, "gt").glob(f"{index:06d}_*_gt.png")))
    return np.asarray(Image.open(path).convert("RGB"))


def rule(gains):
    gains = np.asarray(gains, dtype=float)
    rng = np.random.default_rng(0)
    draws = gains[rng.integers(0, len(gains), size=(DRAWS, len(gains)))].mean(1)
    bootstrap = float(np.quantile(draws, 0.05))
    t_bound = float(gains.mean() - stats.t.ppf(0.95, len(gains) - 1) * gains.std(ddof=1)
                    / math.sqrt(len(gains)))  # fmt: skip
    passed = gains.mean() >= MARGIN_DB and bootstrap > 0 and t_bound > 0
    return {"mean_db": float(gains.mean()), "bootstrap_lower": bootstrap,
            "t_lower": t_bound, "verdict": "PASS" if passed else "FAIL"}  # fmt: skip


def sample_g(val_list, scored_ids):
    """015 section 4b: 20 videos, then 5 scored frames each, random.Random(0)."""
    rng = random.Random(0)
    videos = rng.sample(val_list, 20)
    return {v: sorted(rng.sample(scored_ids[v], 5)) for v in videos}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--video", type=Path, help="smoke: one video directory")
    parser.add_argument("--frames", type=int, nargs="*", default=[10, 50])
    parser.add_argument(
        "--held",
        nargs="*",
        default=[],
        help="parameters held by the 015 section 3 rule: t_d b dr w",
    )
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("reports/gate-g.json"))
    parser.add_argument("--cache-entries", type=int, default=None)
    args = parser.parse_args()
    global CACHE
    CACHE = args.cache_entries
    if not args.smoke:
        raise SystemExit(
            "the full G run needs the user's go-ahead and the A2 V1 "
            "calibration and identifiability outputs; only --smoke is enabled"
        )
    device = torch.device(args.device)
    drunet = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                         device=device)  # fmt: skip
    report = {
        "mode": "smoke (engineering only; no PSNR or floor values)",
        "placeholders": {
            "camera_from_imu": "GyroDVD release convention diag(1,-1,-1); the A2 V1 "
            "calibration on the train subset is not done",
            "identifiability_hold": f"none applied beyond --held {args.held}; the 015 "
            "section 3 analysis is not done",
        },
        "device": str(device),
        "video": str(args.video),
        "frames": [],
    }
    clock = time.perf_counter()
    frames = [Frame(args.video, i, device) for i in args.frames]
    synchronize(device)
    report["seconds_load"] = time.perf_counter() - clock
    clock = time.perf_counter()
    (nuisance, *ws), diagnostics = fit_video(frames, set(args.held))
    synchronize(device)
    report["fit"] = {
        "seconds": time.perf_counter() - clock,
        "loss_decreased": diagnostics["loss_decreased"],
        "converged": diagnostics["converged"],
        "steps": diagnostics["steps"],
        "t_d_within_bracket": abs(float(nuisance[0]) * 1e3 - diagnostics["grid_best_ms"]) <= 1,
    }
    zero = torch.zeros(7, dtype=torch.float64)
    for index, frame, w in zip(args.frames, frames, ws, strict=True):
        entry = {"frame": index, "poses": frame.poses,
                 "support_share": float(frame.mask.float().mean())}  # fmt: skip
        for arm, (nu, ww) in (("a2", (zero, None)), ("oracle", (nuisance, w))):
            clock = time.perf_counter()
            image, nonconverged = restore(frame, nu, ww, drunet)
            synchronize(device)
            entry[f"{arm}_seconds"] = time.perf_counter() - clock
            entry[f"{arm}_nonconverged_solves"] = nonconverged
            entry[f"{arm}_finite"] = bool(image.isfinite().all())
            gyrodvd_metrics(srgb_bytes(image), stored_reference(args.video, index))  # discarded
        report["frames"].append(entry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
