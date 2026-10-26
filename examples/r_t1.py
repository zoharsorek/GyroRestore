#!/usr/bin/env python3
"""019 §24 R20 (rules 9fe6f93, efb36d5): single H vs T1 (robust LS over a ±8 ms H ensemble) vs T4
(σ ×1.4 matched-smoothing control), with B6 as a labelled reference.

    python examples/r_t1.py crops --gallery R20_GALLERY_DIR       # before any T1/T4 output
    python examples/r_t1.py check                                  # offset-0 member ≡ single H
    python examples/r_t1.py run --out DIR

T1 members come from the raw gyro.txt stream (B6's 11 samples do not bracket a shifted window); the
exposure is B6's [0, t_end] on B6's time origin, shifted via nuisance[0]. No training.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from gamma_wrap import dpir  # noqa: E402
from r_eval import SHAPE, SPLITS, nr_metrics  # noqa: E402
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import K_S22, b6_field, encode, load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402
from s_solver_check import DRUNET, GDN  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402
from gyrorestore.artefacts import luminance, ripple_ratio  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import ensemble_operator  # noqa: E402

RAW = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/GyroBlur-Real_dl/GyroBlur-Real")
PREP = Path("data/GyroBlur-Real-prep")
CROPS = Path("reports/s24-t1/r20_crops.json")
OFFSETS_MS = (-8, -4, 0, 4, 8)
T4_SCALE = 1.4
CROP = 192
HIGHLIGHT_SCENES, CLIP = ("014", "027", "082"), 0.98
PARITY_TOL = 1e-5  # relative, fixed before the check (auditor, efb36d5)
MARGIN_S = 0.03  # raw samples kept beyond the shifted window


def raw_operator(scene, meta, offset_ms, device):
    """MotionBlur from the raw gyro stream: B6's window [0, t_end] shifted by offset_ms."""
    rows = [r.split() for r in (RAW / scene / "gyro.txt").read_text().splitlines() if r.strip()]
    origin = meta["times_ns"][0]
    t_end = (meta["times_ns"][-1] - origin) * 1e-9
    t = np.array([(int(r[0]) - origin) * 1e-9 for r in rows])
    keep = (t >= -abs(offset_ms) / 1e3 - MARGIN_S) & (t <= t_end + abs(offset_ms) / 1e3 + MARGIN_S)
    times = torch.tensor(t[keep], dtype=torch.float64)
    rates = torch.tensor([[float(v) for v in r[1:4]] for r, k in zip(rows, keep, strict=True) if k],
                         dtype=torch.float64)  # fmt: skip
    k = torch.tensor(K_S22, dtype=torch.float64).clone()
    k[:2] /= 4
    align = torch.tensor(AXES, dtype=torch.float64)
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = offset_ms / 1e3
    n = pose_count(times, rates, k, 0.0, t_end, SHAPE, camera_from_imu=align, nuisance=nuisance)
    h, w = exposure_homographies(times, rates, k, 0.0, t_end, samples=n, camera_from_imu=align,
                                 nuisance=nuisance)  # fmt: skip
    return MotionBlur(h.float().to(device), w.float().to(device), SHAPE)


def crops(args):
    """Fixed before any T1/T4 output, from B6 output only."""
    if CROPS.exists():
        raise SystemExit(f"{CROPS} exists; crops are fixed once")
    out = {}
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        b6 = np.asarray(Image.open(args.gallery / f"{scene}_b6.png").convert("RGB"), np.float32)
        lum = luminance(torch.from_numpy(b6 / 255).permute(2, 0, 1) ** 2.2)
        g = torch.zeros_like(lum)
        g[:-1] += lum.diff(dim=0).square()
        g[:, :-1] += lum.diff(dim=1).square()
        pooled = torch.nn.functional.avg_pool2d(g[None, None], CROP, stride=8)[0, 0]
        r, c = divmod(int(pooled.argmax()), pooled.shape[1])
        h, w = lum.shape
        rng = random.Random(f"s24-crop-{scene}")
        out[scene] = {"max_grad_b6": [r * 8, c * 8],
                      "random": [rng.randrange(h - CROP), rng.randrange(w - CROP)]}  # fmt: skip
        if scene in HIGHLIGHT_SCENES:  # §23 blob/edge region: most clipped input pixels (y only)
            y = np.asarray(Image.open(PREP / f"{scene}.png").convert("RGB"), np.float32) / 255
            clipped = torch.from_numpy((y.max(2) >= CLIP).astype(np.float32))
            pooled = torch.nn.functional.avg_pool2d(clipped[None, None], CROP, stride=8)[0, 0]
            r, c = divmod(int(pooled.argmax()), pooled.shape[1])
            out[scene]["highlight_y"] = [r * 8, c * 8]
    sha = {s: hashlib.sha256((args.gallery / f"{s}_b6.png").read_bytes()).hexdigest() for s in out}
    CROPS.parent.mkdir(parents=True, exist_ok=True)
    record = {"size": CROP, "stride": 8, "yx": out, "b6_sha256": sha}
    CROPS.write_text(json.dumps(record, indent=1) + "\n")
    print("crops", len(out))


def check(args):
    device = torch.device(args.device)
    worst = 0.0
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        meta, y = load(PREP, scene, device)
        single = own_operator(meta, AXES, SHAPE, device)[0]
        member = raw_operator(scene, meta, 0, device)
        x = torch.rand_like(y)
        ref = single.forward(x)
        diff = float((ref - member.forward(x)).abs().max() / ref.abs().max())
        same_mask = bool((single.mask == member.mask).all())
        worst = max(worst, diff)
        print(scene, f"{diff:.2e}", "mask equal" if same_mask else "MASK DIFFERS", flush=True)
        if diff > PARITY_TOL or not same_mask:
            raise SystemExit(f"PARITY FAIL on {scene}: STOP and report")
    print("parity OK: max relative difference", f"{worst:.2e}", "≤", PARITY_TOL)


S2 = ("s2a", "s2b", "t5")  # t5: S2a + §26 fixed edge weight
S2_WRAP = (False, "high")  # gBh: scalar σ_u, part above 1 passed through (§22)
S2_CLIP, S2_SIGMAS, S2_FREEZE = 0.98, 3.0, 3  # §25: c = 3σ; fixed before any output


def t5_logged(op, y):
    """T5 weight with the committed κ (1a27fc8) asserted; logs its engagement (auditor, f8764e5)."""
    import s26_feasibility2 as f2

    assert f2.T5_KAPPA == 1.0802318857448392
    w = f2.t5_weight(op.homographies, y)
    from s_fair_eval import light_y

    support = op.mask.cpu().numpy() & ~light_y(y.permute(1, 2, 0).cpu())  # as S2b's engagement
    ws = w[0].cpu().numpy()[support]
    stats = {"min": float(ws.min()), "mean": float(ws.mean()), "lt_0.5": float((ws < 0.5).mean()),
             "frame_lt_0.5": float((w < 0.5).float().mean())}  # fmt: skip
    print("T5W", json.dumps(stats), flush=True)
    return w


def s2_terms(arm, y, op):
    """§25: one-sided saturated likelihood (s2a, s2b) and frozen early-residual weights (s2b)."""
    if arm == "w1":  # §30: trust weight (pass 1) + ONE weighted stage at the fitted σ*
        from r30_trust import w1_terms

        return w1_terms(y, op)
    if arm == "e1":  # §29: early stop, one DPIR stage (σ = 49/255), output x_1
        return {"stages": 1}
    if arm == "e1s":  # §30 σ-only: 1-step early stop, start level re-tuned (fit cell σ 15, c 1)
        return {"stages": 1, "start_sigma": 15 / 255}
    if arm == "u1":  # §30 selected uniform-weight cell (σ 25, c 0.35 ≡ DPIR λ 0.23/0.35)
        return {"stages": 1, "start_sigma": 25 / 255, "data_weight": torch.full_like(y[:1], 0.35)}
    if arm == "gt5":  # §26 candidate (auditor 41b85fd ruling): gB + T5 weight, no S2a term
        return {"data_weight": t5_logged(op, y)}
    if arm not in S2:
        return {}
    sat = (y >= S2_CLIP).any(0, keepdim=True) & op.mask.to(y.device)
    terms = {"saturated": sat.expand_as(y).contiguous(), "clip_level": S2_CLIP}
    if arm == "s2b":
        terms |= {"robust_sigmas": S2_SIGMAS, "robust_freeze": S2_FREEZE}
    if arm == "t5":
        terms["data_weight"] = t5_logged(op, y)
    return terms


def grad_energy(image):
    lum = luminance(image)
    return float(lum.diff(dim=0).square().sum() + lum.diff(dim=1).square().sum())


class Ensemble:
    """Duck-typed op for gamma_wrap.dpir: forward/adjoint over the J members, joint valid mask."""

    def __init__(self, members):
        self.forward, self.adjoint = ensemble_operator(
            [m.forward for m in members], [m.adjoint for m in members]
        )
        self.mask = members[0].mask
        for m in members[1:]:
            self.mask = self.mask & m.mask


def run(args):
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    gdn = gyrodeblur.load_network(GDN, device=args.device) if "b6" in args.arms else None
    metrics = nr_metrics(torch.device("cpu"))
    rows = args.out / "rows.jsonl"
    done = set()
    if rows.exists():
        done = {(r["scene"], r["arm"]) for r in map(json.loads, rows.open())}
    for scene in args.scenes or json.loads(SPLITS.read_text())[args.split]:
        meta, y = load(PREP, scene, device)
        for arm in args.arms:
            if (scene, arm) in done:
                continue
            tick = time.perf_counter()
            if arm == "b6":
                with torch.no_grad():
                    x = gyrodeblur.predict(gdn, y, b6_field(meta, device))
                torch.mps.synchronize() if x.is_mps else None
            else:
                op = (Ensemble([raw_operator(scene, meta, o, device) for o in OFFSETS_MS])
                      if arm == "t1" else own_operator(meta, AXES, SHAPE, device)[0])  # fmt: skip
                support = support_of(op, y, "light_y")
                scale = T4_SCALE if arm == "t4" else 1.0
                x, _ = dpir(y, op, support, dru, S2_WRAP if arm in S2 else False,
                            sigma_scale=scale, **s2_terms(arm, y, op))  # fmt: skip
            row = {"scene": scene, "arm": arm, "seconds": time.perf_counter() - tick}
            pixels = encode(x)
            Image.fromarray(pixels).save(args.out / f"{scene}_{arm}.png")
            t = torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad():
                row |= {m: float(f(t)) for m, f in metrics.items()}
            row["grad_energy"] = grad_energy(x.cpu())
            row["ripple"] = ripple_ratio(x.cpu(), y.cpu())
            with rows.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print("ROW", scene, arm, f"{row['seconds']:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--gallery", type=Path, required=True)
    k = sub.add_parser("check")
    k.add_argument("--device", default="mps")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--split", default="monitor", choices=("monitor", "calibration"))
    r.add_argument("--arms", nargs="+", default=["b6", "single", "t1", "t4"])
    r.add_argument("--scenes", nargs="+", help="subset (reproduction check)")
    r.add_argument("--device", default="mps")
    args = parser.parse_args()
    {"crops": crops, "check": check, "run": run}[args.mode](args)


if __name__ == "__main__":
    main()
