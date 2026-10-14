#!/usr/bin/env python3
"""015 Amendment 3: GT-free blind fit F of (theta, w), scored by 2-fold held-out reblur.

PROTOCOL (015 A3, accepted with the auditor's M1-M3 before any code):

  Scene     y, its A2 support, frozen pose count; H(theta, w) as in 019 §7 (theta = t_d, b,
            dr; w = fronto-parallel translation), started at A2. The sharp frame is NEVER
            part of a scene (M3): `scene()` copies everything but it.
  Folds     a fixed 64 px checkerboard intersected with the support: P1 = even blocks,
            P2 = odd blocks.
  Round     (K = 2) restore x1 from P1 and x2 from P2 with the inner restorer (the 018 model,
            untrained: frozen DRUNet, 8 iterations, CG 10, floor3) under the current H; then
            Adam (60 steps, lr 0.05, v1_residual_attribution's scaled units) on
            L = reblur(x1 on P2) + reblur(x2 on P1), with x1, x2 fixed. t_d stays within
            +-20 ms.
  Guard     the 2-fold held-out residual with x1, x2 RE-restored under each H (A2 and the
            final one), so the guard is not the quantity the fit just minimised (M2). A
            frame whose final residual exceeds A2's keeps A2 in a guarded reading.
  Logged    per round: the parameters and L before/after the fit.

  v1        the 20 V1 calibration frames; final DPIR floor3 (CG 300, full support) with the
            blind H vs the A2 H in the same job; frame-0 gate as 018 A8. The sharp reference
            is read only after the fit has returned (M3). Reading (A3):
              RECOVERS  D >= +0.3 dB and CI low > 0;  HURTS  D <= -0.3 dB and CI high < 0;
              NONE      otherwise (conservative: A2 was calibrated on these frames).
  s-ident   M1, local, before any GPU time: 3 S dev cases whose true H is the clean-gyro H
            (nuisance 0, w 0), started from t_d +-10 ms plus a 0.5 deg rotation offset.
            PASS iff the fit recovers >= 50 % of the scaled parameter error on >= 2 of 3
            cases AND on every case the held-out residual at the truth is below the one at
            the perturbed start.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
import u018_pilot  # noqa: E402
from u018_a6_analysis import bootstrap  # noqa: E402

from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402

T_D, BLOCK, ROUNDS, STEPS, LR, TD_BOUND_MS = 0.005, 64, 2, 60, 0.05, 20.0
FLOOR = 7.65 / 255
MARGIN = 0.3
# M1 perturbations (t_d ms, rotation axis, degrees), one per S case
PERTURB = [(10.0, 0, 0.5), (-10.0, 1, 0.5), (10.0, 2, -0.5)]


def checkerboard(shape, block=BLOCK):
    rows, cols = np.indices(shape)
    return (rows // block + cols // block) % 2 == 0


def scene(frame):
    """A copy of a gate_g.Frame without its sharp image (015 A3, M3)."""
    out = gate_g.Frame.__new__(gate_g.Frame)
    keep = ("name", "device", "times", "rates", "start", "end", "k", "align", "shape",
            "y_np", "y", "poses", "mask")  # fmt: skip
    out.__dict__.update({k: frame.__dict__[k] for k in keep})
    out.x = None
    return out


def params_at(nuisance0):
    """Scaled Adam parameters (gate_g units) starting from a physical nuisance."""
    p = {
        "t_d": torch.tensor(float(nuisance0[0]) / gate_g.SCALE["t_d"], dtype=torch.float64),
        "b": nuisance0[1:4] / gate_g.SCALE["b"],
        "dr": nuisance0[4:7] / gate_g.SCALE["dr"],
        "w": [torch.zeros(3, dtype=torch.float64)],
    }
    p = {k: [t.clone().requires_grad_(True) for t in v] if k == "w" else
         v.clone().requires_grad_(True) for k, v in p.items()}  # fmt: skip
    return p


def flat(p):
    return torch.cat([p["t_d"][None], p["b"], p["dr"], p["w"][0]]).detach()


def reblur(sc, nuisance, w, image, mask):
    """||M (H(nuisance, w) image - y)||^2 / |M| through gate_g's checkpointed floor."""
    support, sc.x, sc.mask = sc.mask, image, mask
    try:
        return sc.floor(nuisance, w)
    finally:
        sc.x, sc.mask = None, support


def restore_inner(model, sc, op, fold, support):
    sigma = u018_pilot.blind_sigma(sc.y_np, support.cpu().numpy())
    context, _, _ = u018_pilot.noise_context(sc.y_np, max(sigma, FLOOR))
    with torch.no_grad():
        out, _ = model(sc.y, sigma, op, (fold & support)[None].expand(3, -1, -1), context)
    return out.float()


def heldout(model, sc, nuisance, w, folds, support):
    """2-fold held-out residual with both folds restored under this H."""
    op = sc.operator(nuisance, w)
    x1, x2 = (restore_inner(model, sc, op, f, support) for f in folds)
    with torch.no_grad():
        return float(reblur(sc, nuisance, w, x1, folds[1] & support)
                     + reblur(sc, nuisance, w, x2, folds[0] & support)), (x1, x2)  # fmt: skip


def blind_fit(model, sc, nuisance0, log=print):
    """K rounds of restore-then-fit from nuisance0 (w = 0); returns physical (nuisance, w)."""
    support = sc.mask
    board = torch.from_numpy(checkerboard(tuple(sc.shape))).to(support.device)
    folds = (board, ~board)
    w_scale = [1 / ((sc.end - sc.start) * float(sc.k[0, 0]))]
    p = params_at(nuisance0)
    rounds = []
    start_residual = None
    for k in range(ROUNDS):
        nuisance, (w,) = gate_g.unpack(p, w_scale)
        residual, (x1, x2) = heldout(model, sc, nuisance.detach(), w.detach(), folds, support)
        start_residual = residual if k == 0 else start_residual
        optimizer = torch.optim.Adam([p["t_d"], p["b"], p["dr"], *p["w"]], lr=LR)
        losses = []
        for _ in range(STEPS):
            nuisance, (w,) = gate_g.unpack(p, w_scale)
            loss = reblur(sc, nuisance, w, x1, folds[1] & support) + reblur(
                sc, nuisance, w, x2, folds[0] & support
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                p["t_d"].clamp_(-TD_BOUND_MS, TD_BOUND_MS)
            losses.append(float(loss.detach()))
        rounds.append({"heldout_before": residual, "fit_first": losses[0],
                       "fit_last": losses[-1], "params": flat(p).tolist()})  # fmt: skip
        log("ROUND", k, json.dumps(rounds[-1]))
    nuisance, (w,) = gate_g.unpack(p, w_scale)
    nuisance, w = nuisance.detach(), w.detach()
    final, _ = heldout(model, sc, nuisance, w, folds, support)
    return nuisance, w, {"rounds": rounds, "heldout_start": start_residual,
                         "heldout_final": final, "params_scaled": flat(p).tolist()}  # fmt: skip


def inner_model(drunet, device):
    model, _ = u018_pilot.build_model(drunet, "sigma", 8, 10, device)
    return model.eval().requires_grad_(False)


# ---------------------------------------------------------------- M1: S identifiability


def s_scene(root, case, starts, stream, mats, device, pad=None):
    """An S dev case as a scene (true H: clean gyro, nuisance 0, w 0); no sharp image."""
    observed, _, light, _, _ = u018_pilot.dev_case(root, case, starts, stream, mats)
    s = starts[case - 1]
    pad = pad or u018_pilot.PAD  # 015 A4 widens it so t_d +-20 ms stays bracketed
    t_ns, rates = stream[0][s - pad : s + 11 + pad], stream[1][s - pad : s + 11 + pad]
    sc = gate_g.Frame.__new__(gate_g.Frame)
    sc.name, sc.device = str(case), device
    sc.times = torch.tensor((t_ns - t_ns[pad]) * 1e-9, dtype=torch.float64)
    sc.rates = torch.tensor(rates, dtype=torch.float64)
    sc.start, sc.end = 0.0, float(sc.times[pad + 10])
    sc.k, sc.align = u018_pilot.K64.clone(), torch.eye(3, dtype=torch.float64)
    sc.shape = u018_pilot.SHAPE
    sc.y_np = observed.numpy()
    sc.y = observed.permute(2, 0, 1).float().contiguous().to(device)
    sc.poses = gate_g.pose_count(sc.times, sc.rates, sc.k, sc.start, sc.end, sc.shape,
                                 camera_from_imu=sc.align)  # fmt: skip
    valid = sc.operator(torch.zeros(7, dtype=torch.float64), None).mask
    sc.mask = valid & ~torch.from_numpy(light).to(valid.device)
    sc.x = None
    return sc


def scaled_error(scaled):
    """Euclidean norm of the scaled parameters (truth = 0 in every coordinate)."""
    return float(np.linalg.norm(scaled))


def s_ident(args, device):
    model = inner_model(args.drunet, device)
    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    starts = [int(v) for v in (args.root / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in rows], np.int64),
              np.array([[float(v) for v in r[1:]] for r in rows]))  # fmt: skip
    mats = u018_pilot.rsblur.matrices()
    results = []
    for case, (ms, axis, degrees) in zip(dev_ids[: args.frames], PERTURB, strict=False):
        began = time.perf_counter()
        sc = s_scene(args.root, case, starts, stream, mats, device)
        start = torch.zeros(7, dtype=torch.float64)
        start[0] = ms * 1e-3
        start[4 + axis] = math.radians(degrees)
        start_scaled = flat(params_at(start)).numpy()
        nuisance, w, info = blind_fit(model, sc, start)
        board = torch.from_numpy(checkerboard(tuple(sc.shape))).to(sc.mask.device)
        zero7, zero3 = torch.zeros(7, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
        truth, _ = heldout(model, sc, zero7, zero3, (board, ~board), sc.mask)
        error0, error1 = scaled_error(start_scaled), scaled_error(info["params_scaled"])
        row = {"case": case, "perturbation": [ms, axis, degrees], "error_start": error0,
               "error_end": error1, "recovered": 1 - error1 / error0,
               "heldout_truth": truth, "heldout_start": info["heldout_start"],
               "heldout_final": info["heldout_final"], "rounds": info["rounds"],
               "seconds": time.perf_counter() - began}  # fmt: skip
        results.append(row)
        print("CASE", json.dumps(row), flush=True)
    recovered = sum(r["recovered"] >= 0.5 for r in results)
    sees = all(r["heldout_truth"] < r["heldout_start"] for r in results)
    verdict = "PASS" if recovered >= 2 and sees else "FAIL"
    summary = {"recovered_ge_half": recovered, "truth_below_start_all": sees,
               "verdict": verdict, "cases": len(results)}  # fmt: skip
    print("M1", json.dumps(summary), flush=True)
    return {"summary": summary, "rows": results}


# ---------------------------------------------------------------- V1 run


def reading(delta, ci):
    if delta >= MARGIN and ci[0] > 0:
        return "RECOVERS"
    if delta <= -MARGIN and ci[1] < 0:
        return "HURTS"
    return "NONE"


def summarise(rows):
    gains = [r["blind"]["psnr_db"] - r["a2"]["psnr_db"] for r in rows]
    delta, ci = bootstrap(gains)
    out = {"frames": len(rows), "delta": delta, "ci": ci,
           "improved": float(np.mean(np.array(gains) > 0)),
           "ssim": float(np.mean([r["blind"]["ssim"] - r["a2"]["ssim"] for r in rows])),
           "reading": reading(delta, ci)}  # fmt: skip
    worse = [n for n, r in enumerate(rows) if r["heldout_final"] > r["heldout_start"]]
    guarded = bootstrap([0.0 if n in worse else g for n, g in enumerate(gains)])
    out["guard"] = {"frames_kept_a2": worse, "delta": guarded[0], "ci": guarded[1],
                    "reading": reading(*guarded)}  # fmt: skip
    return out


def v1(args, device):
    from v1_transfer_ceiling import a2_frame, run_dpir, score

    model = inner_model(args.drunet, device)
    dru = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=device)  # fmt: skip
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][: args.frames]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, pick in enumerate(picks):
        began = time.perf_counter()
        frame, base = a2_frame(args.root, pick, device)
        sc = scene(frame)
        del frame  # M3: the fit sees only the scene
        nuisance, w, info = blind_fit(model, sc, base)
        reference = gate_g.stored_reference(  # M3: read only after the fit returned
            args.root / "GyroVD_Syn_train" / pick["video"], pick["index"]
        )
        row = {"video": pick["video"], "index": pick["index"],
               "b0": gyrodvd_metrics(gate_g.srgb_bytes(sc.y), reference),
               "nuisance": nuisance.tolist(), "w": w.tolist()} | info  # fmt: skip
        for arm, op in (("a2", sc.operator(base, None)), ("blind", sc.operator(nuisance, w))):
            out, sigma, bad = run_dpir(dru, sc, op)
            row[arm] = score(out, reference) | {"sigma": sigma, "nonconverged": bad}
        inner = restore_inner(model, sc, sc.operator(base, None), torch.ones_like(sc.mask),
                              sc.mask)  # fmt: skip
        row["inner_a2_psnr"] = score(inner, reference)["psnr_db"]  # auditor (3): descriptive
        row["seconds"] = time.perf_counter() - began
        rows.append(row)
        with (args.out_dir / "rows.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(n, f"{row['seconds']:.0f} s", flush=True)
    summary = summarise(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("BLINDFIT", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("v1", "s-ident"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-entries", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None, help="v1: 20; s-ident: 3")
    args = parser.parse_args()
    gate_g.CACHE = args.cache_entries
    device = torch.device(args.device)
    if args.mode == "s-ident":
        args.frames = args.frames or 3
        args.out_dir.mkdir(parents=True, exist_ok=True)
        result = s_ident(args, device)
        (args.out_dir / "m1.json").write_text(json.dumps(result, indent=1) + "\n")
    else:
        args.frames = args.frames or 20
        v1(args, device)


if __name__ == "__main__":
    main()
