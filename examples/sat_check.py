#!/usr/bin/env python3
"""019 §13 blocking check (auditor rule, committed before output): oracle sat_mask vs light_y.

uv run python examples/sat_check.py --finetuned R2A --drunet DRUNET --out DIR
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

CASES = [97, 309, 417, 572, 718, 978, 1061, 2112, 2695, 2770, 3075, 3225, 4275, 4291, 4629, 5005,
         5128, 5151, 5372, 5485]  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for light in ("oracle", "y"):
        out = args.out / f"{light}.jsonl"
        cmd = [sys.executable, "-u", "examples/s_fair_eval.py", "run", "--device", args.device,
               "--fair-only", "--conversion", "unshift", "--light", light, "--finetuned",
               args.finetuned, "--drunet", args.drunet, "--out", str(out), "--ids", *map(str, CASES)]  # fmt: skip
        subprocess.run(cmd, check=True)
        rows[light] = {
            r["id"]: r["fair_psnr"] for r in map(json.loads, out.read_text().splitlines())
        }
    delta = [rows["y"][c] - rows["oracle"][c] for c in CASES]
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(delta, len(delta))) for _ in range(10_000)]
    ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    mean = float(np.mean(delta))
    summary = {"cases": CASES, "delta": delta, "mean": mean, "ci95": ci,
               "small": bool(abs(mean) <= 0.1 and -0.2 <= ci[0] and ci[1] <= 0.2)}  # fmt: skip
    Path("reports/sat-check.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
