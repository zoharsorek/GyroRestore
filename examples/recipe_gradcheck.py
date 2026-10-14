#!/usr/bin/env python3
"""019 §9: gradient test of loss w.r.t. the recipe through H(recipe) -> 018 unroll.

Must pass before any end-to-end RecipeNet GPU run (auditor, 14 Oct). On one 64 x 64 crop of
V1 calibration frame 0 (A2 H, its frozen valid mask):
  loss(p) = mean((Unrolled(y; H(A2 + p * scale)) - x)^2), p = the 10 scaled recipe
  parameters (t_d, b xyz, dr xyz, w xyz) at 0 (exactly A2).
  CPU float64: autograd vs central finite differences (step 1e-3 scaled); PASS iff for every
  parameter |ad - fd| <= 1e-3 * max|fd| + 1e-2 * |fd|.
  --device mps (float32): forward + backward finite, and cosine(ad_mps, ad_cpu) >= 0.99.
The restorer is the 018 model (8 iterations, CG 10, floor3) with the given DRUNet weights
(--finetuned: an 018 A7 state dict, else the published DRUNet), all frozen.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
import u018_pilot  # noqa: E402
from v1_transfer_ceiling import a2_frame  # noqa: E402

from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402

CROP, STEP = 64, 1e-3


def scales(frame):
    """Physical units per scaled unit for the 10 recipe parameters (gate_g's units)."""
    w = 1 / ((frame.end - frame.start) * float(frame.k[0, 0]))
    return torch.tensor([gate_g.SCALE["t_d"]] + [gate_g.SCALE["b"]] * 3
                        + [gate_g.SCALE["dr"]] * 3 + [w] * 3, dtype=torch.float64)  # fmt: skip


def crop_problem(frame, base):
    """(y, x, k, mask, poses) for a centred CROP x CROP window, K shifted to the crop."""
    h, w = frame.shape
    top, left = (h - CROP) // 2, (w - CROP) // 2
    k = frame.k.clone()
    k[0, 2] -= left
    k[1, 2] -= top
    window = (slice(None), slice(top, top + CROP), slice(left, left + CROP))
    y, x = frame.y[window].cpu().double(), frame.x[window].cpu().double()
    poses = pose_count(frame.times, frame.rates, k, frame.start, frame.end, (CROP, CROP),
                       camera_from_imu=frame.align, nuisance=base)  # fmt: skip
    return y, x, k, poses


def make_loss(frame, base, model, device, dtype):
    y, x, k, poses = crop_problem(frame, base)
    scale = scales(frame)
    zero = torch.zeros(10, dtype=torch.float64)
    h0, w0 = exposure_homographies(
        frame.times, frame.rates, k, frame.start, frame.end,
        samples=poses, camera_from_imu=frame.align, nuisance=base,
    )  # fmt: skip
    mask = MotionBlur(h0, w0, (CROP, CROP)).mask.to(device)
    y, x = y.to(device, dtype), x.to(device, dtype)
    sigma = blind_sigma(y.permute(1, 2, 0).cpu().double().numpy(), mask.cpu().numpy())
    context, _, _ = u018_pilot.noise_context(
        y.permute(1, 2, 0).cpu().double().numpy(), max(sigma, u018_pilot.FLOOR)
    )

    def loss(p):
        phys = base + (p * scale)[:7]
        h, w = exposure_homographies(frame.times, frame.rates, k, frame.start, frame.end,
                                     samples=poses, camera_from_imu=frame.align,
                                     nuisance=phys, translation=(p * scale)[7:])  # fmt: skip
        # cast on the CPU first: MPS has no float64, so the backward cast must happen there
        op = MotionBlur(h.to(dtype).to(device), w.to(dtype).to(device), (CROP, CROP), mask=mask)
        out, _ = model(y, sigma, op, mask[None].expand(3, -1, -1), context)
        return (out - x).square().mean()

    return loss, zero


def restorer(drunet, finetuned, device, dtype):
    model, _ = u018_pilot.build_model(drunet, "denoiser", 8, 10, torch.device("cpu"))
    if finetuned:
        model.load_state_dict(torch.load(finetuned, map_location="cpu"))
    return model.eval().requires_grad_(False).to(device, dtype)


def autograd(loss, p):
    p = p.clone().requires_grad_(True)
    value = loss(p)
    value.backward()
    return float(value), p.grad.clone()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--finetuned", default=None)
    parser.add_argument("--mps", action="store_true", help="also the float32 MPS check")
    args = parser.parse_args()
    pick = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][0]
    frame, base = a2_frame(args.root, pick, torch.device("cpu"))
    cpu = torch.device("cpu")
    loss, p0 = make_loss(frame, base, restorer(args.drunet, args.finetuned, cpu, torch.float64),
                         cpu, torch.float64)  # fmt: skip
    value, ad = autograd(loss, p0)
    fd = torch.zeros(10, dtype=torch.float64)
    with torch.no_grad():
        for i in range(10):
            e = torch.zeros(10, dtype=torch.float64)
            e[i] = STEP
            fd[i] = (loss(p0 + e) - loss(p0 - e)) / (2 * STEP)
    ok = bool(((ad - fd).abs() <= 1e-3 * fd.abs().max() + 1e-2 * fd.abs()).all())
    out = {"loss": value, "ad": ad.tolist(), "fd": fd.tolist(), "cpu_pass": ok}
    if args.mps:
        mps = torch.device("mps")
        loss32, _ = make_loss(frame, base, restorer(args.drunet, args.finetuned, mps,
                                                    torch.float32), mps, torch.float32)  # fmt: skip
        v32, ad32 = autograd(loss32, p0)
        cos = float(torch.nn.functional.cosine_similarity(ad32[None], ad[None])[0])
        finite = bool(math.isfinite(v32) and ad32.isfinite().all())
        out |= {"mps_loss": v32, "mps_finite": finite, "mps_cosine": cos,
                "mps_pass": finite and cos >= 0.99}  # fmt: skip
    print("GRADCHECK", json.dumps(out), flush=True)
    raise SystemExit(0 if out["cpu_pass"] and out.get("mps_pass", True) else 1)


if __name__ == "__main__":
    main()
