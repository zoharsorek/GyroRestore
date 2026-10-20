#!/usr/bin/env python3
"""Two V1 dev checks on the 20 calibration frames (reports/v1-a2-calibration.json), one job.

PROTOCOL (018 Amendment 8 and docs/019-hypernet-draft.md §7; committed before any output):

  Frames    the 20 V1 calibration frames (43 reserved V1 train videos; development data that
            already informed floor3, IRLS c and the attribution; a dev gate, not a claim).
            Never reads the 100 V1 like-for-like frames, V1 val/test, S test or 016 frames.
  H (A2)    camera_from_imu diag(1, -1, -1), t_d = +5 ms; pose count at that calibration;
            support = the operator's valid mask; sigma = max(blind, 7.65/255) (floor3).
  Score     V1 convention: gyrodvd_metrics on sRGB bytes (round(clip ** (1/2.2) x 255)).

  transfer  (018 A8) the 018 model (8 iterations, CG 10, context MLP at identity, floor3)
            with the frozen published DRUNet vs the 018 A7 end checkpoint (DRUNet fine-tuned
            on S). D = fine-tuned - frozen, paired by frame.
  ceiling   (019 §7) DPIR floor3 (frozen DRUNet, restore_pnp, CG cap 300) with (a) the A2 H
            and (b) the oracle H: the A2 H plus the frame's "both" fit (t_d, b, dr, w) redone
            at FULL resolution with v1_residual_attribution's fit (Adam, 60 steps, lr 0.05,
            poses frozen at A2). Each arm uses its own operator's valid mask. D = (b) - (a).
            Guard: a frame whose fit ends with floor_ratio > 1 also gets a guarded reading
            with its oracle set to its A2 result (D = 0), so a failed fit is not a ceiling
            loss. An upper bound for this H family (theta offset + w), fitted with the sharp
            GT; not for H in general.

  Both      bootstrap 95 % CI of the mean D (10,000 resamples, default_rng(0)), the share of
            frames improved, D SSIM, each arm vs B0. Readings as frozen in the amendments:
              transfer  TRANSFERS  D >= +0.3 dB and CI low > 0;
                        OVERFIT    D <= -0.3 dB and CI high < 0;
                        NEUTRAL    otherwise.
              ceiling   PASS       D >= +0.3 dB and CI low > 0;  FAIL otherwise.

    python examples/v1_transfer_ceiling.py --root SUBSET_DIR --drunet CKPT \\
        --finetuned END_PT --out-dir OUT [--parts transfer ceiling] [--frames N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
import u018_pilot  # noqa: E402
from u018_a6_analysis import bootstrap  # noqa: E402
from v1_residual_attribution import FITS, fit  # noqa: E402

from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402
from gyrorestore.refine import Refiner  # noqa: E402

T_D = 0.005
FLOOR = 7.65 / 255
MARGIN = 0.3


def a2_frame(root, pick, device):
    frame = gate_g.Frame(root / "GyroVD_Syn_train" / pick["video"], pick["index"], device)
    base = torch.zeros(7, dtype=torch.float64)
    base[0] = T_D
    frame.poses = gate_g.pose_count(
        frame.times,
        frame.rates,
        frame.k,
        frame.start,
        frame.end,
        frame.shape,
        camera_from_imu=frame.align,
        nuisance=base,
    )
    frame.mask = frame.operator(base, None).mask  # as v1_residual_attribution's fit frame
    return frame, base


def score(image, reference):
    return gyrodvd_metrics(gate_g.srgb_bytes(image), reference)


def unrolled(drunet, finetuned, device):
    """The 018 model at its A7 configuration; with `finetuned`, the A7 end state."""
    state = torch.load(finetuned, map_location=device) if finetuned is not None else None
    head = state is not None and any(k.startswith("head.") for k in state)  # 019 §13 arm B
    refiner = (
        Refiner.from_state(state) if state and "refiner.intro.weight" in state else None
    )  # §16
    model, _ = u018_pilot.build_model(drunet, "denoiser", 8, 10, device, head=head, refiner=refiner)
    if state is not None:
        model.load_state_dict(state)
    return model.eval()


def run_unrolled(model, frame, op):
    support = op.mask.cpu().numpy()
    sigma = blind_sigma(frame.y_np, support)
    context, _, _ = u018_pilot.noise_context(frame.y_np, max(sigma, FLOOR))
    with torch.no_grad():
        out, converged = model(frame.y, sigma, op, op.mask[None].expand(3, -1, -1), context)
    return out, sigma, sum(not c for c in converged)


def run_dpir(drunet, frame, op):
    support = op.mask.cpu().numpy()
    sigma = max(blind_sigma(frame.y_np, support), FLOOR)
    result = restore_pnp(
        frame.y,
        op.forward,
        op.adjoint,
        lambda x, s: denoise(drunet, x, s),
        noise_sigma=sigma,
        mask=op.mask[None].expand(3, -1, -1),
    )
    return result.image, sigma, sum(not r.converged for r in result.solves)


def reading(part, delta, ci):
    if part == "ceiling":
        return "PASS" if delta >= MARGIN and ci[0] > 0 else "FAIL"
    if delta >= MARGIN and ci[0] > 0:
        return "TRANSFERS"
    if delta <= -MARGIN and ci[1] < 0:
        return "OVERFIT"
    return "NEUTRAL"


ARMS = {"transfer": ("frozen", "finetuned"), "ceiling": ("a2", "oracle")}


def summarise(part, rows):
    first, second = ARMS[part]
    gains = [r[second]["psnr_db"] - r[first]["psnr_db"] for r in rows]
    delta, ci = bootstrap(gains)
    out = {
        "frames": len(rows),
        "delta": delta,
        "ci": ci,
        "improved": float(np.mean(np.array(gains) > 0)),
        "ssim": float(np.mean([r[second]["ssim"] - r[first]["ssim"] for r in rows])),
        "minus_b0": {
            arm: float(np.mean([r[arm]["psnr_db"] - r["b0"]["psnr_db"] for r in rows]))
            for arm in (first, second)
        },
        "nonconverged": {arm: sum(r[arm]["nonconverged"] for r in rows) for arm in (first, second)},
        "reading": reading(part, delta, ci),
    }
    failed = [n for n, r in enumerate(rows) if r.get("fit", {}).get("floor_ratio", 0) > 1]
    if failed:  # 019 §7 guard: a fit that ended worse than A2 counts as no gain, not a loss
        guarded = bootstrap([0.0 if n in failed else g for n, g in enumerate(gains)])
        out["failed_fits"] = failed
        out["guarded"] = {"delta": guarded[0], "ci": guarded[1], "reading": reading(part, *guarded)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--finetuned", type=Path, help="018 A7 end.pt (transfer part)")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="019 §11 R1: compare --finetuned against this checkpoint, not frozen",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-entries", type=int, default=None)
    parser.add_argument("--frames", type=int, default=20, help="smoke: first N frames")
    parser.add_argument("--parts", nargs="+", default=list(ARMS), choices=list(ARMS))
    args = parser.parse_args()
    if "transfer" in args.parts and args.finetuned is None:
        parser.error("the transfer part needs --finetuned")
    gate_g.CACHE = args.cache_entries
    device = torch.device(args.device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][: args.frames]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    if "transfer" in args.parts:
        models = {
            "frozen": unrolled(args.drunet, args.baseline, device),
            "finetuned": unrolled(args.drunet, args.finetuned, device),
        }
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    rows = {part: [] for part in args.parts}
    for n, pick in enumerate(picks):
        began = time.perf_counter()
        frame, base = a2_frame(args.root, pick, device)
        reference = gate_g.stored_reference(
            args.root / "GyroVD_Syn_train" / pick["video"], pick["index"]
        )
        b0 = gyrodvd_metrics(gate_g.srgb_bytes(frame.y), reference)
        op = frame.operator(base, None)
        for part in args.parts:
            tick = time.perf_counter()
            row = {"video": pick["video"], "index": pick["index"], "b0": b0}
            if part == "transfer":
                for arm, model in models.items():
                    out, sigma, bad = run_unrolled(model, frame, op)
                    row[arm] = score(out, reference) | {"sigma": sigma, "nonconverged": bad}
            else:
                nuisance, w, losses = fit(frame, FITS["both"])
                row["fit"] = {
                    "nuisance": nuisance.tolist(),
                    "w": w.tolist(),
                    "floor_ratio": losses[-1] / losses[0],
                }
                for arm, arm_op in (("a2", op), ("oracle", frame.operator(nuisance, w))):
                    out, sigma, bad = run_dpir(dru, frame, arm_op)
                    row[arm] = score(out, reference) | {"sigma": sigma, "nonconverged": bad}
            row["seconds"] = time.perf_counter() - tick
            rows[part].append(row)
            with (args.out_dir / f"{part}.rows.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        print(n, f"{time.perf_counter() - began:.0f} s", flush=True)
    summary = {part: summarise(part, r) for part, r in rows.items()}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("V1CHECK", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
