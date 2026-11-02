#!/usr/bin/env python3
"""019 §33 block split (rules pre-registered in 6f4fd51, before this ran). Read only on the data.

Guard G from the |Δindex| of direct same-scene edges (8ff20a8 rule) within ±600; K = 4 val blocks
of 125; train = indices farther than G from every block; seeded val-monitor (102) and pilot-train
(500) draws; the leak gate (val monitor vs ALL train-split images).

    python examples/s33_split.py --sharp DIR --scenes JSON --split JSON --out DIR
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from s33_scenes import CORR, HAM, popcount
from s33_source_check import dhash, thumb

BAND, K, B, N_VAL, N_TRAIN = 600, 4, 125, 102, 500


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--sharp", "--scenes", "--split", "--out"):
        a.add_argument(k, required=True)
    args = a.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = out / "features.npz"
    if feats.exists():
        f = np.load(feats)
        cases, h, t = f["cases"], f["h"], f["t"]
    else:
        files = sorted(Path(args.sharp).glob("[0-9]*.png"))
        cases = np.array([int(p.stem) for p in files])
        grays = [Image.open(p).convert("L") for p in files]
        h = np.array([dhash(g) for g in grays], np.uint64)
        t = np.stack([thumb(g) for g in grays])
        np.savez(feats, cases=cases, h=h, t=t)
    assert np.array_equal(cases, np.arange(1, len(cases) + 1)), "cases must be 1..N"
    n = len(cases)
    gaps = []
    for i in range(n):
        j = np.arange(i + 1, min(i + BAND + 1, n))
        edge = (popcount(h[i] ^ h[j]) <= HAM) | (t[j] @ t[i] >= CORR)
        gaps.extend((j[edge] - i).tolist())
    gaps = np.array(gaps)
    g = math.ceil(max(1.5 * gaps.max(), np.percentile(gaps, 99.9)))
    centres = [1 + round(k * (n - 1) / (K - 1)) for k in range(K)]
    blocks = [(max(1, min(c - B // 2, n - B + 1)), max(1, min(c - B // 2, n - B + 1)) + B - 1)
              for c in centres]  # fmt: skip
    idx = np.arange(1, n + 1)
    in_block = np.zeros(n, bool)
    dist = np.full(n, np.inf)
    for lo, hi in blocks:
        in_block |= (idx >= lo) & (idx <= hi)
        dist = np.minimum(dist, np.maximum(np.maximum(lo - idx, idx - hi), 0))
    val_all, train_all = idx[in_block], idx[dist > g]
    rng = np.random.default_rng(0)
    val = np.sort(rng.choice(val_all, N_VAL, replace=False))
    train = np.sort(rng.choice(train_all, N_TRAIN, replace=False))
    vi, ti = val - 1, train_all - 1
    ham = popcount(h[vi, None] ^ h[None, ti])
    corr = t[vi] @ t[ti].T
    order = np.dstack(np.unravel_index(np.argsort(-corr, axis=None), corr.shape))[0][:10]
    closest = [(int(val[i]), int(train_all[j]), int(ham[i, j]), float(corr[i, j]))
               for i, j in order]  # fmt: skip
    for k, (vc, tc, _, _) in enumerate(closest):
        im = [Image.open(Path(args.sharp) / f"{x:06d}.png").convert("RGB").resize((640, 360))
              for x in (vc, tc)]  # fmt: skip
        Image.fromarray(np.concatenate([np.asarray(x) for x in im], 1)).save(
            out / f"closest{k}_val{vc:06d}_train{tc:06d}.png"
        )
    scene = json.loads(Path(args.scenes).read_text())["scene"]
    leak = {str(b): int((ham <= b).any(1).sum()) for b in (10, 14, 18)}
    report = {"rule": "6f4fd51", "edges": len(gaps), "gap_max": int(gaps.max()),
              "gap_p999": float(np.percentile(gaps, 99.9)), "guard": g, "blocks": blocks,
              "val_pool": len(val_all), "train_pool": len(train_all), "leak": leak,
              "gate_pass": leak["10"] == 0, "max_corr": float(corr.max()), "closest": closest,
              "pilot_train_scenes": len({scene[str(c)] for c in train})}  # fmt: skip
    (out / "split.json").write_text(json.dumps(report, indent=1) + "\n")
    Path(args.split).write_text(json.dumps(
        {"rule": "6f4fd51", "guard": g, "blocks": blocks, "val_monitor": val.tolist(),
         "pilot_train": train.tolist(), "val_pool": val_all.tolist(),
         "train_pool": train_all.tolist()}) + "\n")  # fmt: skip
    print(json.dumps({k: v for k, v in report.items() if k != "closest"}))


if __name__ == "__main__":
    main()
