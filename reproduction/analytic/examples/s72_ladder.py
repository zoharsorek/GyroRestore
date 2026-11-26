#!/usr/bin/env python3
"""019 §72 B1: forward-model ladder, DPIR-8 vs GyroDeblurNet per rung (pre-registered 347e58b).

Rungs from the §67 bundle (bitwise replays of the dataset chain), the 8 dev crops:
  R0 H·X (R1_81) · R1 original_avg_blur · R2a colour_without_sat · R2b deterministic_with_sat ·
  R3 noisy_seeded · R4 actual_cached_y (R1 is bundled: pasted objects are inside the publisher's
  avg_blur, so R1 is also scored on background / foreground regions)
DPIR-8: §69 tight (rtol 1e-6, cap 1500), mask = support ∩ ¬light_y(y), σ = max(blind_sigma, FLOOR).
GyroDeblurNet: clean field from the same poses (§71 Phase 0); at R4 also its B6-fair field
(descriptive). Scoring: §68 central192 scopes. Gap g = PSNR(DPIR) − PSNR(GDN).

    python examples/s72_ladder.py --out DIR [--device mps] [--cases ...]
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s67_bundle import load_case  # noqa: E402
from s68_controls import measures  # noqa: E402
from s71_phase0 import gdn_field  # noqa: E402
from s_fair_eval import light_y  # noqa: E402

from gyrorestore import gyrodeblur, hprime, kernel_set  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

BUNDLE = Path(os.environ.get("LADDER_INPUTS", ".")) / "forward-attribution-v1"
S68 = Path(os.environ.get("LADDER_INPUTS", ".")) / "fixed-h-stage-comparison-v1"
DRUNET = Path(os.environ.get("DRUNET_CHECKPOINT", "drunet_color.pth"))
GDN = Path(os.environ.get("GDN_CHECKPOINT", "gdn_synth_epoch300.pt"))
CASES = [2515, 3514, 3568, 3582, 3699, 3873, 3917, 3974]
RUNGS = ("R0", "R1", "R2a", "R2b", "R3", "R4")
STAGE = dict(R1="original_avg_blur", R2a="colour_without_sat", R2b="deterministic_with_sat",
             R3="noisy_seeded", R4="actual_cached_y")  # fmt: skip
GATED = RUNGS  # auditor Q2: R2 split into R2a / R2b
FLOOR, REAL_FLOOR = 0.005, 7.65 / 255


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_case(case, dev, dru, gdn, out):
    data = load_case(BUNDLE, case)
    scopes = torch.load(S68 / str(case) / "inputs.pt", weights_only=True)["scopes"]
    rec = data["operators"]["R1_81"]
    shape = tuple(rec["shape"])
    op = MotionBlur(rec["poses"].to(dev), rec["masses"].to(dev), shape, mask=rec["support"].to(dev),
                    cache_entries=50_000_000, gather_adjoint=False)  # fmt: skip
    x_true = data["X"]
    clean_field = gdn_field(op, shape).to(dev)
    top, left = data["geometry"]["box"]
    fair = kernel_set.native_field(hprime.Geometry(**data["geometry"]), case, top, left, 384)
    m = data["masks"]
    scopes = dict(scopes, bg=scopes["score"] & m["background_candidate"],
                  fg=scopes["score"] & (m["foreground_review"] | m["uncertain_band"]))  # fmt: skip
    true_sigma = float(data["noise_moments"]["variance"].mean().sqrt())
    rows, tensors = {}, {}

    def dpir(yd, mask, sigma):
        result = restore_pnp(
            yd, op.forward, op.adjoint,
            lambda z, s: gamma_denoise(dru, z, s, sigma_map=False),
            noise_sigma=sigma, stages=8, cg_steps=1500, rtol=1e-6,
            mask=mask.to(dev)[None].expand_as(yd).contiguous(),
        )  # fmt: skip
        return result.image.cpu(), all(s.converged for s in result.solves)

    for rung in RUNGS:
        y = (data["predictions"]["R1_81"] if rung == "R0" else data["stages"][STAGE[rung]]).float()
        light = torch.from_numpy(light_y(y.permute(1, 2, 0)))
        mask = rec["support"] & ~light
        blind = blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy())
        sigma = max(blind, FLOOR)
        yd = y.to(dev)
        out_d, conv = dpir(yd, mask, sigma)
        g_clean = gyrodeblur.predict(gdn, yd, clean_field).cpu()
        row = dict(sigma_alg=sigma, blind_sigma=blind, floor_bound=blind < FLOOR,
                   light_fraction=float(light.float().mean()), all_converged=conv,
                   dpir=measures(out_d, x_true, scopes),
                   gdn=measures(g_clean, x_true, scopes))  # fmt: skip
        psnr = {k: row[k]["score"]["psnr_unclipped"] for k in ("dpir", "gdn")}
        row["gap_db"] = psnr["dpir"] - psnr["gdn"]
        tensors[rung] = dict(dpir=out_d, gdn=g_clean)
        if rung in ("R3", "R4"):  # descriptive: oracle σ, real-pipeline floor
            row["true_sigma"] = true_sigma
            for name, s in (("dpir_oracle_sigma", true_sigma),
                            ("dpir_real_floor", max(blind, REAL_FLOOR))):  # fmt: skip
                o, c = dpir(yd, mask, s)
                row[name] = dict(sigma=s, converged=c, **measures(o, x_true, scopes))
                tensors[rung][name] = o
        if rung == "R4":  # descriptive, NOT a fair pair: DPIR has exact H, GDN the corrupted field
            g_fair = gyrodeblur.predict(gdn, yd, fair.to(dev)).cpu()
            row["gdn_b6_fair_field_not_fair_pair"] = measures(g_fair, x_true, scopes)
            tensors[rung]["gdn_b6_fair_field"] = g_fair
        rows[rung] = row
        print(f"CASE {case} {rung} dpir {psnr['dpir']:.2f} gdn {psnr['gdn']:.2f} "
              f"gap {row['gap_db']:+.2f} sigma {sigma:.4f}", flush=True)  # fmt: skip
    path = out / f"{case}.pt"
    torch.save(tensors, path)
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")
    return dict(case=case, rungs=rows)


def readings(recs):
    med = {r: float(np.median([c["rungs"][r]["gap_db"] for c in recs])) for r in RUNGS}
    abs_med = {r: {k: float(np.median([c["rungs"][r][k]["score"]["psnr_unclipped"] for c in recs]))
                   for k in ("dpir", "gdn")} for r in RUNGS}  # fmt: skip  # A1
    mean = {r: float(np.mean([c["rungs"][r]["gap_db"] for c in recs])) for r in RUNGS}
    wins = {r: int(sum(c["rungs"][r]["gap_db"] > 0 for c in recs)) for r in RUNGS}
    steps = {f"{a}->{b}": med[a] - med[b] for a, b in zip(GATED[:-1], GATED[1:], strict=True)}
    total = med["R0"] - med["R4"]
    dominant = [k for k, d in steps.items() if total >= 1.0 and d >= 1.0 and d >= 0.5 * total]
    verdict = dominant or ("none: D < 1 dB" if total < 1.0 else "spread")  # A3
    return dict(median_gap=med, median_psnr=abs_med, mean_gap=mean, dpir_wins=wins,
                step_drops=steps, total_drop=total, dominant=verdict)  # fmt: skip


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--cases", type=int, nargs="*", default=CASES)
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    gdn = gyrodeblur.load_network(GDN, device=args.device)
    recs = [run_case(c, dev, dru, gdn, out) for c in args.cases]
    summary = dict(commit_preregistration="347e58b", device=str(dev), floor=FLOOR,
                   readings=readings(recs), cases=recs)  # fmt: skip
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=1) + "\n")
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")
    print("READINGS", json.dumps(summary["readings"]), flush=True)
    print("LADDER_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
