#!/usr/bin/env python3
"""019 §12 unshift test (auditor rule, committed before output): see the doc for the reading.

uv run python examples/unshift_check.py --finetuned A7_END --drunet DRUNET --device mps --out DIR
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from s_fair_eval import ROOT, SHAPE, converted, fair_field, stream, window  # noqa: E402

from gyrorestore.benchmark import LUMA  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

FSR = Path("reports/fitshift-restore-check.json")


def fidelity(case, starts, st):
    t_ns, rates = window(case, starts, st)
    vectors, _, d = fair_field(case, t_ns, rates)
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g = torch.tensor(rates, dtype=torch.float64)
    count = pose_count(t, g, u018_pilot.K64, 0.0, float(t[-1]), SHAPE)
    ops = {"true": exposure_homographies(t, g, u018_pilot.K64, 0.0, float(t[-1]), samples=count)}
    ops |= {m: converted(vectors, m) for m in ("dense2px", "fitshift", "unshift")}
    ops = {k: MotionBlur(h.float(), w.float(), SHAPE, cache_entries=0) for k, (h, w) in ops.items()}
    sharp = np.asarray(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"), np.float32)
    x = torch.from_numpy(sharp / 255 @ LUMA)[None]
    with torch.no_grad():
        out = {k: op.forward(x)[0].numpy() for k, op in ops.items()}
    mask = np.logical_and.reduce([op.mask.numpy() for op in ops.values()])
    rms = {
        k: float(np.sqrt(np.mean((out[k] - out["true"])[mask] ** 2))) for k in out if k != "true"
    }
    return rms | {"case": case, "d_abs": float(np.hypot(*d))}


def restore(args, mode, ids):
    out = args.out / f"{mode}.jsonl"
    cmd = [sys.executable, "-u", "examples/s_fair_eval.py", "run", "--device", args.device,
           "--fair-only", "--conversion", mode, "--finetuned", args.finetuned, "--drunet",
           args.drunet, "--out", str(out), "--ids", *map(str, ids)]  # fmt: skip
    subprocess.run(cmd, check=True)  # resumes: cases already in `out` are skipped
    return {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fsr = json.loads(FSR.read_text())
    ids = sorted(fsr["cases"] + [14])
    starts, st = stream()
    fid = [fidelity(c, starts, st) for c in ids]
    for row in fid:
        print("FID", json.dumps(row), flush=True)
    d_abs = {r["case"]: r["d_abs"] for r in fid}
    corr = float(np.corrcoef([d_abs[c] for c in fsr["cases"]], fsr["delta"])[0, 1])
    dense, unshift = restore(args, "dense2px", ids), restore(args, "unshift", ids)
    delta = [unshift[c]["fair_psnr"] - dense[c]["fair_psnr"] for c in ids]
    gap = [dense[c]["stored_clean_psnr"] - dense[c]["fair_psnr"] for c in ids]
    mean = float(np.mean(delta))
    summary = {
        "cases": ids,
        "fidelity_median": {
            m: float(np.median([r[m] for r in fid])) for m in ("dense2px", "fitshift", "unshift")
        },
        "corr_fitshift_delta_vs_abs_d": corr,
        "delta_unshift_minus_dense2px": delta,
        "mean_delta": mean,
        "positive": int(sum(x > 0 for x in delta)),
        "wins": bool(mean >= 0.2 and sum(x > 0 for x in delta) >= 7),
        "headroom_fraction": mean / float(np.mean(gap)),
    }  # fmt: skip
    Path("reports/unshift-check.json").write_text(
        json.dumps({"summary": summary, "fidelity": fid}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
