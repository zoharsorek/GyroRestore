#!/usr/bin/env python3
"""019 §12: is fitshift a free restoration gain? (auditor rule, committed before output)

(i)  case 14: forward rms vs the dense truth for dense2px and fitshift, and the fitted d vs the true d.
(ii) 8 cases (random.Random("fitshift-restore") over subset150 minus 14): A7 FAIR PSNR with fitshift
     and with dense2px, both run here through s_fair_eval (--fair-only).
GPU-worthy iff mean(fitshift - dense2px) >= +0.2 dB on the 8 and (i) shows no unexplained mismatch.

    uv run python examples/fitshift_restore_check.py --finetuned A7_END --drunet DRUNET --device mps --out DIR
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fitshift_check import operators, rms_table  # noqa: E402
from s_fair_eval import SEED_OFFSET, converted, fair_field, stream, window  # noqa: E402
from shift_model_check import fit_shift  # noqa: E402

from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.motion_field import decode  # noqa: E402


def cases():
    subset = json.loads(Path("reports/u018-subset150.json").read_text())["ids"]
    return sorted(random.Random("fitshift-restore").sample([c for c in subset if c != 14], 8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    starts, st = stream()
    rms = rms_table(14, operators(14, SEED_OFFSET, starts, st))
    vectors, _, d = fair_field(14, *window(14, starts, st))
    fitted = fit_shift(decode(vectors).point_homographies, np.array(K))
    part1 = {
        "dense2px": rms("dense2px", "truth"),
        "fitshift": rms("fitshift", "truth"),
        "d_true": d.tolist(),
        "d_fit": np.asarray(fitted).tolist(),
    }
    print("CASE14", json.dumps(part1), flush=True)
    ids = [str(c) for c in cases()]
    rows = {}
    for mode in ("fitshift", "dense2px"):
        out = args.out / f"{mode}.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-u",
                "examples/s_fair_eval.py",
                "run",
                "--device",
                args.device,
                "--fair-only",
                "--conversion",
                mode,
                "--finetuned",
                args.finetuned,
                "--drunet",
                args.drunet,
                "--out",
                str(out),
                "--ids",
                *ids,
            ],
            check=True,
        )
        rows[mode] = {
            r["id"]: r["fair_psnr"] for r in map(json.loads, out.read_text().splitlines())
        }
    delta = [rows["fitshift"][int(c)] - rows["dense2px"][int(c)] for c in ids]
    summary = {
        "case14": part1,
        "cases": [int(c) for c in ids],
        "delta": delta,
        "mean_delta": float(np.mean(delta)),
        "gpu_worthy_part_ii": bool(np.mean(delta) >= 0.2),
    }
    Path("reports/fitshift-restore-check.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
