#!/usr/bin/env python3
"""019 §33 source disjointness on the fast subset (user, 2 Nov: "on the subset we've made already";
auditor: hashed manifest + unit test before any training). Read only.

For every train and val frame record: assert its stored sharp equals GyroBlur-Synth
train/sharp/{case:06d}.png pixel for pixel; then the decoded-pixel sha256 (exact duplicates) and
a 64-bit difference hash + 32×32 luminance thumbnail (near duplicates: the same scene, e.g.
consecutive video frames). Writes the manifest (committed) and a panel of the closest train–val
pairs (SSD) to look at.

    python examples/s33_source_check.py --frames DIR --sharp DIR --manifest JSON --out DIR
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

NEAR_BITS = 10  # dHash Hamming distance at or below which a train–val pair is flagged
PANEL = 20


def dhash(gray: Image.Image) -> int:
    a = np.asarray(gray.resize((9, 8), Image.BILINEAR), np.float32)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def thumb(gray: Image.Image) -> np.ndarray:
    a = np.asarray(gray.resize((32, 32), Image.BILINEAR), np.float32).flatten()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--frames", "--sharp", "--manifest", "--out"):
        a.add_argument(k, required=True)
    args = a.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, thumbs = [], []
    for path in sorted(Path(args.frames).glob("[tv]*_frames_[0-9][0-9][0-9][0-9].pt")):
        for r in torch.load(path, weights_only=False):
            case = int(r["case"])
            sharp = r["sharp"].numpy()
            png = np.asarray(Image.open(Path(args.sharp) / f"{case:06d}.png").convert("RGB"))
            assert np.array_equal(sharp, png), f"case {case}: record sharp != sharp/{case:06d}.png"
            gray = Image.fromarray(sharp).convert("L")
            split = path.name.split("_")[0]
            rows.append({"split": split, "case": case, "draw": int(r["draw"]),
                         "sha256": hashlib.sha256(sharp.tobytes()).hexdigest(),
                         "dhash": f"{dhash(gray):016x}"})  # fmt: skip
            thumbs.append(thumb(gray))
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    va = [i for i, r in enumerate(rows) if r["split"] == "val"]
    t = np.stack(thumbs)
    corr = t[va] @ t[tr].T  # val × train thumbnail correlation
    hv = np.array([int(rows[i]["dhash"], 16) for i in va], np.uint64)
    ht = np.array([int(rows[i]["dhash"], 16) for i in tr], np.uint64)
    ham = np.vectorize(lambda x: bin(int(x)).count("1"))(hv[:, None] ^ ht[None])
    exact = sorted({rows[i]["sha256"] for i in va} & {rows[i]["sha256"] for i in tr})
    near = [(rows[va[i]]["case"], rows[tr[j]]["case"], int(ham[i, j]), float(corr[i, j]))
            for i, j in zip(*np.nonzero(ham <= NEAR_BITS), strict=True)]  # fmt: skip
    order = np.dstack(np.unravel_index(np.argsort(-corr, axis=None), corr.shape))[0][:PANEL]
    closest = [(rows[va[i]]["case"], rows[tr[j]]["case"], int(ham[i, j]), float(corr[i, j]))
               for i, j in order]  # fmt: skip
    for n, (vc, tc, _, _) in enumerate(closest):
        im = [Image.open(Path(args.sharp) / f"{c:06d}.png").convert("RGB").resize((640, 360))
              for c in (vc, tc)]  # fmt: skip
        Image.fromarray(np.concatenate([np.asarray(x) for x in im], 1)).save(
            out / f"pair{n:02d}_val{vc:06d}_train{tc:06d}.png"
        )
    summary = {"train": len(tr), "val": len(va),
               "train_cases": len({rows[i]["case"] for i in tr}),
               "val_cases": len({rows[i]["case"] for i in va}),
               "exact_cross": exact, "near_bits": NEAR_BITS,
               "near_cross": near, "closest": closest}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps({"near_bits": NEAR_BITS, "rows": rows}) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "closest"}))
    print("closest (val, train, hamming, corr):", closest[:8])


if __name__ == "__main__":
    main()
