"""DPIR's per-iteration flip/rotate (upstream main_dpir_deblur x8) on the untrained 018 model.

Upstream DPIR transforms x by mode i % 8 before the denoiser of iteration i and inverts it
after (Terris et al. CVPR 2024: equivariant PnP). Our wrapper drops it (drunet.py). This
compares the untrained 018 model (floor3, 8 iterations, CG 10) with and without it on the
first N S0(a)-ordered dev cases, same synthesis and metrics as u018_pilot's dev pass. Eval
only, frozen weights. A wrapper, so src/ and the 018 init-cache key are untouched.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from u018_pilot import S0A_ROWS, build_model, evaluate  # noqa: E402

from gyrorestore import rsblur  # noqa: E402

# upstream augment_img_tensor4 modes as (quarter turns, flip H): mode i is rot90 k then flip
MODES = [(0, False), (1, True), (0, True), (3, False), (2, True), (1, False), (2, False), (3, True)]


def transform(x, mode, inverse=False):
    k, flip = MODES[mode]
    if inverse:
        return (x.flip(-2) if flip else x).rot90(-k, (-2, -1))
    x = x.rot90(k, (-2, -1))
    return x.flip(-2) if flip else x


class X8(nn.Module):
    """Wraps the prior; the i-th call uses mode i % 8 (one call per HQS iteration)."""

    def __init__(self, prior):
        super().__init__()
        self.prior, self.calls = prior, 0

    def forward(self, stacked):
        mode = self.calls % 8
        self.calls += 1
        return transform(self.prior(transform(stacked, mode)), mode, inverse=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=int, default=1_500_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)

    x = torch.randn(4, 16, 24)
    assert all(torch.equal(transform(transform(x, m), m, inverse=True), x) for m in range(8))

    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    s0a = {json.loads(x)["id"] for x in Path(S0A_ROWS).read_text().splitlines()}
    ids = sorted(dev_ids, key=lambda c: (c not in s0a, c))[: args.cases]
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

    results = {}
    for label in ("plain", "x8"):
        model, _ = build_model(args.drunet, "sigma", 8, 10, device)
        if label == "x8":
            model.prior = X8(model.prior)

            def reset(module, _inputs):
                module.prior.calls = 0  # every image starts at mode 0, like upstream

            model.register_forward_pre_hook(reset)
        results[label] = evaluate(model, ids, args, starts, stream, mats, device, label)

    pairs = list(zip(results["plain"]["rows"], results["x8"]["rows"], strict=True))
    gains = {
        k: [b[k] - a[k] for a, b in pairs if a[k] is not None and b[k] is not None]
        for k in ("psnr", "ssim", "support", "border", "light")
    }  # fmt: skip
    summary = {k: {"mean": float(np.mean(v)), "better": int(np.sum(np.array(v) > 0)), "n": len(v)}
               for k, v in gains.items()}  # fmt: skip
    print("X8_GAIN", json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ids": ids, "summary": summary} | results, default=str) + "\n")


if __name__ == "__main__":
    main()
