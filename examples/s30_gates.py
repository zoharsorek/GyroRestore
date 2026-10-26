#!/usr/bin/env python3
"""019 §30 evaluation gates (pre-registered 3b9c38f, tolerance 789d803), from the CUDA rows.

G1 no-harm vs the 1-step early stop: X ∈ {e1s, u1}, Δ(X − e1) CI low ≥ −0.05 dB on S50 AND V1.
G2 uniform weight: Δ(u1 − e1s) CI low > 0.05 dB on S50. Reported: X − gB (S50), X − single (V1).
MPS re-check: CUDA e1 / gB / single vs the cited MPS rows; aggregate |Δ| ≤ 0.01 dB, per case ≤ 0.05;
R20 ripple / grad energy ≤ 1 % relative, blob fraction ≤ 0.01 percentage points.
Paired case bootstrap: 1,000 resamples, rng 0.

    python examples/s30_gates.py --out-dir DIR_WITH_s50_v1_r20 --record reports/s30/eval_gates.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s24_diag import BLACK, BLOB_Y  # noqa: E402

B = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
PREP = Path("data/GyroBlur-Real-prep")


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n": len(d), "mean_db": float(d.mean()), "median_db": float(np.median(d)),
            "ci95": [float(lo), float(hi)], "frac_better": float((d > 0).mean())}  # fmt: skip


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def s50_table(rows):
    return {r["case"]: {k[len("pre_dpir_") :]: v["psnr_db"] for k, v in r.items() if k != "case"}
            for r in rows}  # fmt: skip


def v1_table(rows):
    t = {}
    for r in rows:
        t.setdefault((r["video"], r["index"]), {})[r["arm"]] = r["psnr_db"]
    return t


def delta(table, x, y):
    keys = sorted(k for k, v in table.items() if x in v and y in v)
    return paired([table[k][x] for k in keys], [table[k][y] for k in keys])


def recheck(cuda, mps, arm):
    keys = sorted(k for k in cuda if arm in cuda[k] and k in mps and arm in mps[k])
    d = np.array([cuda[k][arm] - mps[k][arm] for k in keys])
    agg = float(np.mean([cuda[k][arm] for k in keys]) - np.mean([mps[k][arm] for k in keys]))
    return {"n": len(keys), "aggregate_delta_db": agg, "max_abs_db": float(np.abs(d).max()),
            "p95_abs_db": float(np.quantile(np.abs(d), 0.95)),
            "faults_gt_0.05": [str(k) for k, v in zip(keys, d, strict=True) if abs(v) > 0.05],
            "pass": abs(agg) <= 0.01 and bool((np.abs(d) <= 0.05).all())}  # fmt: skip


def blob(folder, scene, arm):
    x = (
        np.asarray(Image.open(folder / f"{scene}_{arm}.png").convert("RGB"), np.float64) / 255
    ) ** 2.2
    y = np.asarray(Image.open(PREP / f"{scene}.png").convert("RGB"), np.float64) / 255
    return float(((x.mean(2) < BLACK) & (y.mean(2) > BLOB_Y)).mean())


def r20_recheck(cuda_dir, mps_dir, arm):
    cuda = {r["scene"]: r for r in jsonl(cuda_dir / "rows.jsonl") if r["arm"] == arm}
    mps = {r["scene"]: r for r in jsonl(mps_dir / "rows.jsonl") if r["arm"] == arm}
    worst = {"ripple": 0.0, "grad_energy": 0.0, "blob_pp": 0.0}
    for s in sorted(cuda):
        for m in ("ripple", "grad_energy"):
            worst[m] = max(worst[m], abs(cuda[s][m] / mps[s][m] - 1))
        b = abs(blob(cuda_dir, s, arm) - blob(mps_dir, s, arm)) * 100
        worst["blob_pp"] = max(worst["blob_pp"], b)
    ok = worst["ripple"] <= 0.01 and worst["grad_energy"] <= 0.01 and worst["blob_pp"] <= 0.01
    return {"n": len(cuda), "max_rel_ripple": worst["ripple"],
            "max_rel_grad_energy": worst["grad_energy"], "max_blob_pp": worst["blob_pp"],
            "pass": ok}  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    s50 = s50_table(jsonl(args.out_dir / "s50_rows.jsonl"))
    v1 = v1_table(jsonl(args.out_dir / "v1_rows.jsonl"))
    rec = {"s50": {}, "v1": {}}
    for x in ("e1s", "u1"):
        rec["s50"][f"{x}_minus_e1"] = delta(s50, x, "e1")
        rec["v1"][f"{x}_minus_e1"] = delta(v1, x, "e1")
        rec["s50"][f"{x}_minus_gB"] = delta(s50, x, "gB")
        rec["v1"][f"{x}_minus_single"] = delta(v1, x, "single")
        rec[f"G1_{x}"] = (rec["s50"][f"{x}_minus_e1"]["ci95"][0] >= -0.05
                          and rec["v1"][f"{x}_minus_e1"]["ci95"][0] >= -0.05)  # fmt: skip
    rec["s50"]["e1_minus_gB"] = delta(s50, "e1", "gB")
    rec["v1"]["e1_minus_single"] = delta(v1, "e1", "single")
    rec["s50"]["u1_minus_e1s"] = delta(s50, "u1", "e1s")
    rec["v1"]["u1_minus_e1s"] = delta(v1, "u1", "e1s")
    rec["G2_uniform_weight"] = rec["s50"]["u1_minus_e1s"]["ci95"][0] > 0.05
    rec["mean_psnr"] = {
        "s50": {a: float(np.mean([v[a] for v in s50.values()])) for a in ("gB", "e1", "e1s", "u1")},
        "v1": {
            a: float(np.mean([v[a] for v in v1.values()])) for a in ("single", "e1", "e1s", "u1")
        },
    }
    mps_s50 = s50_table(jsonl("reports/s20/s_rows.jsonl") + jsonl("reports/s20/s50_rows.jsonl"))
    for c, v in s50_table(jsonl("reports/s29/s50_e1_rows.jsonl")).items():
        mps_s50.setdefault(c, {}).update(v)
    mps_v1 = v1_table(jsonl(B / "s24-t1/rows.jsonl"))
    rec["mps_recheck"] = {
        "s50_gB": recheck(s50, mps_s50, "gB"),
        "s50_e1": recheck(s50, mps_s50, "e1"),
        "v1_single": recheck(v1, mps_v1, "single"),
        "v1_e1": recheck(v1, mps_v1, "e1"),
        "r20_single": r20_recheck(args.out_dir / "r20", B / "s24-r20", "single"),
        "r20_e1": r20_recheck(args.out_dir / "r20", B / "s24-r20", "e1"),
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("G1_e1s", "G1_u1", "G2_uniform_weight")}))


if __name__ == "__main__":
    main()
