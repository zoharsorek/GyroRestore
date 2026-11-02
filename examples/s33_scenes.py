#!/usr/bin/env python3
"""019 §33 scene grouping (rule pre-registered in 8ff20a8, before the run). Read only.

Graph over all S-train sharp images, all pairs: edge iff dHash Hamming ≤ 10 OR 32×32 luminance
thumbnail correlation ≥ 0.9 (s33_source_check's features); scene = connected component. Pilot
train = the fast subset's train frames whose scene holds no val frame. Reports (not tuned): val
frames with a remaining train neighbour at dHash ≤ 10 / 14 / 18, the max remaining correlation,
the 5 closest remaining pairs (panels), N_train and distinct train scenes.

    python examples/s33_scenes.py --sharp DIR --subset MANIFEST --manifest JSON --out DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from s33_source_check import dhash, thumb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HAM, CORR, BLOCK = 10, 0.9, 500


def popcount(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--sharp", "--subset", "--manifest", "--out"):
        a.add_argument(k, required=True)
    args = a.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.sharp).glob("[0-9]*.png"))
    cases = np.array([int(p.stem) for p in files])
    hashes, thumbs = [], []
    for p in files:
        gray = Image.open(p).convert("L")
        hashes.append(dhash(gray))
        thumbs.append(thumb(gray))
    h, t = np.array(hashes, np.uint64), np.stack(thumbs)
    rows, cols = [], []
    for i0 in range(0, len(h), BLOCK):  # all pairs, in blocks
        sl = slice(i0, i0 + BLOCK)
        edge = (popcount(h[sl, None] ^ h[None]) <= HAM) | (t[sl] @ t.T >= CORR)
        i, j = np.nonzero(edge)
        rows.append(i + i0)
        cols.append(j)
    r, c = np.concatenate(rows), np.concatenate(cols)
    n_scenes, label = connected_components(coo_matrix((np.ones(len(r)), (r, c)), (len(h),) * 2))
    scene = dict(zip(cases.tolist(), label.tolist(), strict=True))
    index = {cs: k for k, cs in enumerate(cases.tolist())}
    subset = json.loads(Path(args.subset).read_text())["rows"]
    val = [x["case"] for x in subset if x["split"] == "val"]
    train = [x["case"] for x in subset if x["split"] == "train"]
    val_scenes = {scene[v] for v in val}
    kept = [c for c in train if scene[c] not in val_scenes]
    vi, ki = [index[v] for v in val], [index[k] for k in kept]
    ham = popcount(h[vi, None] ^ h[None, ki])
    corr = t[vi] @ t[ki].T
    order = np.dstack(np.unravel_index(np.argsort(-corr, axis=None), corr.shape))[0][:5]
    closest = [(val[i], kept[j], int(ham[i, j]), float(corr[i, j])) for i, j in order]
    for n, (vc, tc, _, _) in enumerate(closest):
        im = [Image.open(Path(args.sharp) / f"{x:06d}.png").convert("RGB").resize((640, 360))
              for x in (vc, tc)]  # fmt: skip
        Image.fromarray(np.concatenate([np.asarray(x) for x in im], 1)).save(
            out / f"remaining{n}_val{vc:06d}_train{tc:06d}.png"
        )
    report = {"images": len(h), "scenes": int(n_scenes), "ham": HAM, "corr": CORR,
              "val": len(val), "val_scenes": len(val_scenes),
              "train_before": len(train), "n_train": len(kept),
              "train_scenes": len({scene[k] for k in kept}),
              "dropped": sorted(set(train) - set(kept)),
              "val_with_neighbour": {str(b): int((ham <= b).any(1).sum()) for b in (10, 14, 18)},
              "max_corr_remaining": float(corr.max()), "closest_remaining": closest}  # fmt: skip
    (out / "scenes.json").write_text(json.dumps(report, indent=1) + "\n")
    Path(args.manifest).write_text(json.dumps(
        {"rule": "8ff20a8", "ham": HAM, "corr": CORR, "scene": scene, "pilot_train": kept,
         "val": val}) + "\n")  # fmt: skip
    print(json.dumps({k: v for k, v in report.items() if k != "dropped"}))


if __name__ == "__main__":
    main()
