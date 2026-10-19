#!/usr/bin/env python3
"""019 §13 input-derived saturation detector (auditor rule, committed before output): see the doc.

select   8 candidates on 40 S train ids: pooled recall/IoU vs sat_mask; max IoU s.t. recall >= 0.8.
confirm  20 new dev cases, R2a + unshift FAIR PSNR with masks chosen / light_y / oracle.

    uv run python examples/sat_detector.py select
    uv run python examples/sat_detector.py confirm --finetuned R2A --drunet DRUNET --device mps
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_fair_eval import ROOT, SHAPE, converted, fair_field, stream, window  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.saturation import light  # noqa: E402

TRAIN = [66, 96, 113, 159, 168, 371, 934, 1032, 1082, 1087, 1334, 1356, 1368, 1461, 1462, 1595,
         1790, 1805, 1905, 2008, 2108, 2380, 2441, 2550, 2595, 2672, 2700, 2932, 3076, 3272, 3644,
         4252, 4618, 4717, 4984, 5031, 5070, 5093, 5356, 5386]  # fmt: skip
CONFIRM = [151, 1136, 1337, 1650, 1679, 1829, 2014, 2409, 2796, 2937, 3065, 3084, 3475, 3793,
           4080, 4156, 4850, 5200, 5216, 5276]  # fmt: skip
CANDIDATES = list(
    itertools.product((0.95, 0.98), (False, True), (False, True))
)  # t, dilate, spread
LIGHT_Y = (0.98, True, False)


def case(c, starts, st, mats, device="cpu"):
    observed, reference, oracle, _, _ = u018_pilot.dev_case(ROOT, c, starts, st, mats)
    vectors, _, _ = fair_field(c, *window(c, starts, st))
    h, w = converted(vectors, "unshift")
    op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE, cache_entries=0)
    return observed, reference, oracle, op


def select(_args):
    starts, st = stream()
    mats = rsblur.matrices()
    tally = {k: [0, 0, 0] for k in CANDIDATES}  # intersection, predicted, oracle
    for c in TRAIN:
        observed, _, oracle, op = case(c, starts, st, mats)
        for k in CANDIDATES:
            m = light(observed, op, *k)
            tally[k][0] += int((m & oracle).sum())
            tally[k][1] += int(m.sum())
            tally[k][2] += int(oracle.sum())
        print("SEL", c, flush=True)
    table = [
        {
            "threshold": k[0],
            "dilation": k[1],
            "spread": k[2],
            "recall": i / o,
            "iou": i / (p + o - i),
        }
        for k, (i, p, o) in tally.items()
    ]
    ok = [r for r in table if r["recall"] >= 0.8]
    chosen = max(ok, key=lambda r: r["iou"]) if ok else max(table, key=lambda r: r["recall"])
    out = {"table": table, "chosen": chosen, "recall_bar_met": bool(ok)}
    Path("reports/sat-detector-select.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def ci(x, draws=10_000):
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(x, len(x))) for _ in range(draws)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def confirm(args):
    chosen = json.loads(Path("reports/sat-detector-select.json").read_text())["chosen"]
    k = (chosen["threshold"], chosen["dilation"], chosen["spread"])
    device = torch.device(args.device)
    model = restorer(args.drunet, args.finetuned, device)
    starts, st = stream()
    mats = rsblur.matrices()
    rows = []
    for c in CONFIRM:
        observed, reference, oracle, op = case(c, starts, st, mats, device)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        row = {"id": c}
        for arm, sat in (("chosen", light(observed, op, *k)), ("light_y", light(observed, op, *LIGHT_Y)),
                         ("oracle", oracle)):  # fmt: skip
            support = op.mask.cpu().numpy() & ~sat
            sigma, context = noise(observed.numpy(), support)
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            with torch.no_grad():
                out, _ = model(y, sigma, op, mask, context=context)
            row[arm] = gyroblur_metrics(out.cpu(), reference)["psnr_db"]
        rows.append(row)
        print("ROW", json.dumps(row), flush=True)
    d_y = [r["chosen"] - r["light_y"] for r in rows]
    d_o = [r["chosen"] - r["oracle"] for r in rows]
    summary = {
        "chosen": chosen,
        "rows": rows,
        "chosen_minus_light_y": {"mean": float(np.mean(d_y)), "ci95": ci(d_y)},
        "chosen_minus_oracle": {"mean": float(np.mean(d_o)), "ci95": ci(d_o)},
    }
    summary["adopt_chosen"] = not summary["chosen_minus_light_y"]["ci95"][1] < 0
    Path("reports/sat-detector-confirm.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("select", "confirm"))
    parser.add_argument("--finetuned")
    parser.add_argument("--drunet")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    (select if args.mode == "select" else confirm)(args)


if __name__ == "__main__":
    main()
