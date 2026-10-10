#!/usr/bin/env python3
"""S0(a) device parity (002 G6, S0(a) device amendment): both arms on MPS vs CUDA.

Runs s0a_matched_gap.run_case unchanged on 3 NON-dev S train IDs, drawn by random.Random(3)
from the non-dev IDs on disk, and saves every output and row. --compare then reports
max |output difference| and the paired PSNR differences; PASS iff every |dPSNR| <= 0.01 dB.
The per-case seconds give the S0(a) cost estimate. No dev image is read.

    uv run --frozen python examples/s0a_device_parity.py --device mps --out-dir DIR \\
        --gdn CKPT --drunet CKPT
    uv run --frozen python examples/s0a_device_parity.py --compare DIR_MPS DIR_CUDA
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s0a_matched_gap import ROOT, guarded, run_case  # noqa: E402

from gyrorestore import gyrodeblur, rsblur  # noqa: E402
from gyrorestore import operator as operator_module  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402

TOLERANCE_DB = 0.01


def parity_ids():
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    on_disk = sorted(int(p.stem) for p in (ROOT / "train/sharp").glob("*.png") if p.stem.isdigit())
    return sorted(random.Random(3).sample([i for i in on_disk if i not in dev], 3))


def run(args):
    if args.cache_entries is not None:
        operator_module.CACHE_ENTRIES = args.cache_entries
    device = torch.device(args.device)
    starts = [int(x) for x in (ROOT / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    lines = [line.split() for line in (ROOT / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
    models = (
        gyrodeblur.load_network(args.gdn, device=args.device),
        load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                    device=device),
        rsblur.matrices(),
    )  # fmt: skip
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in parity_ids():
        began = time.perf_counter()
        row, outputs = guarded(
            lambda ctx, c=case: run_case(c, starts, stream, models, device, ctx), case, device
        )
        row["seconds"] = time.perf_counter() - began
        rows.append(row)
        print(case, f"{row['seconds']:.0f} s", flush=True)
        if outputs is not None:
            np.savez(args.out_dir / f"{case:06d}.npz", **{k: v.numpy() for k, v in outputs.items()})
    (args.out_dir / "rows.json").write_text(
        json.dumps({"device": str(device), "rows": rows}, indent=1) + "\n"
    )


def compare(left, right):
    a, b = (json.loads((d / "rows.json").read_text()) for d in (left, right))
    result = {"devices": [a["device"], b["device"]], "cases": [], "tolerance_db": TOLERANCE_DB}
    for ra, rb in zip(a["rows"], b["rows"], strict=True):
        assert ra["id"] == rb["id"]
        oa, ob = (np.load(d / f"{ra['id']:06d}.npz") for d in (left, right))
        scored = ("_psnr", "_support", "_border", "_light")
        dpsnr = {k: rb[k] - ra[k] for k in ra if k.endswith(scored)
                 and ra[k] is not None and rb.get(k) is not None}  # fmt: skip
        result["cases"].append({
            "id": ra["id"],
            "max_abs_output_difference": max(float(np.abs(oa[k] - ob[k]).max()) for k in oa.files),
            "psnr_differences": dpsnr,
            "seconds": [ra["seconds"], rb["seconds"]],
        })  # fmt: skip
    worst = max(abs(v) for c in result["cases"] for v in c["psnr_differences"].values())
    result["max_abs_dpsnr_db"] = worst
    result["verdict"] = "PASS" if worst <= TOLERANCE_DB else "FAIL"
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--gdn")
    parser.add_argument("--drunet")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--cache-entries", type=int, default=None)
    args = parser.parse_args()
    compare(*args.compare) if args.compare else run(args)


if __name__ == "__main__":
    main()
