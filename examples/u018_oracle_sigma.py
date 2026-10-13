"""018 A6 matched oracle-sigma reference: the UNTRAINED model at CG 10 with S0(a)'s scalar
oracle sigma (std of observed - noiseless over the support), floor off as in S0(a)'s oracle
arm, on the S0(a) cases inside the 150 subset. Same dev synthesis, metrics and model as
u018_pilot's init pass; only sigma differs. Rows are appended per case as they finish.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402

from gyrorestore import rsblur  # noqa: E402


def oracle_cases(limit=None):
    """{case: oracle sigma} for the S0(a) cases inside the committed 150 subset."""
    subset = set(json.loads(Path(u018_pilot.SUBSET).read_text())["ids"])
    rows = [json.loads(x) for x in Path(u018_pilot.S0A_ROWS).read_text().splitlines()]
    cases = {r["id"]: r["noisy_oracle_sigma"] for r in rows if r["id"] in subset}
    return dict(sorted(cases.items())[:limit])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="smoke: first N cases")
    parser.add_argument(
        "--blind", action="store_true", help="smoke: blind sigma, floor on (= init)"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=int, default=1_500_000_000)
    parser.add_argument("--out", type=Path, required=True, help="rows .jsonl, appended per case")
    args = parser.parse_args()
    device = torch.device(args.device)
    cases = oracle_cases(args.limit)
    starts = [
        int(v)
        for v in (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (
        np.array([int(r[0]) for r in rows], np.int64),
        np.array([[float(v) for v in r[1:]] for r in rows]),
    )
    mats = rsblur.matrices()
    model, _ = u018_pilot.build_model(args.drunet, "sigma", 8, 10, device)
    if not args.blind:
        model.floor = 0.0
    estimate = u018_pilot.blind_sigma
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for case, oracle in cases.items():
        if not args.blind:
            u018_pilot.blind_sigma = lambda *_, s=oracle: s  # evaluate's sigma is the oracle
        part = u018_pilot.evaluate(model, [case], args, starts, stream, mats, device, "oracle")
        u018_pilot.blind_sigma = estimate
        row = part["rows"][0] | {"oracle_sigma": oracle, "blind": args.blind}
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
    print("ORACLE_DONE", len(cases), flush=True)


if __name__ == "__main__":
    main()
