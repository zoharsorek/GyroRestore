#!/usr/bin/env python3
"""019 §72 B1b: fresh GyroBlur-Synth TRAIN crops (pre-registered; committed before the ladder run).

Used set U: every case in the s45 canonical manifest, the s32 val monitor and the case lists of
reports s45–s72. Candidates: frames 1…5500 of repo-data/GyroBlur-Synth/train, ±30 indices away from
U, in a seeded permutation (rng 72001); one 384² crop per frame at a seeded even (top, left).
Accepted iff the full sharp frame's 64-bit dHash is > 10 bits from every U frame (the real guard).
Stops at 60. Scene groups for the bootstrap: dHash ≤ 10 or |Δindex| ≤ 184 (§33's same-scene gap).

    python examples/s72_select.py --out reports/s72-b1b-crops.json
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

TRAIN = Path("/Volumes/PortableSSD/Zohar Research/repo-data/GyroBlur-Synth/train")
MANIFEST = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s45-broader-pilot-canonical/"
                "manifest.json")  # fmt: skip
N, EXCLUDE, DHASH_MIN, SEED, GROUP_GAP = 60, 30, 10, 72001, 184


def used_cases():
    used = {int(r["case"]) for r in json.loads(MANIFEST.read_text())}
    text = Path("reports/s32/val_monitor.json").read_text()
    used |= {int(x) for x in re.findall(r"\d+", text) if 1 <= int(x) <= 5500}
    for f in sorted(glob.glob("reports/s4[5-9]*.json") + glob.glob("reports/s[5-7]*.json")):
        for k in re.findall(r'"cases?"\s*:\s*\[?([\d,\s"]+)\]?', Path(f).read_text()):
            used |= {int(x) for x in re.findall(r"\d+", k) if 1 <= int(x) <= 5500}
    return sorted(used)


def dhash(case):
    g = Image.open(TRAIN / "sharp" / f"{case:06d}.png").convert("L").resize((9, 8))
    a = np.asarray(g, np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    args = a.parse_args()
    assert TRAIN.parts[-3:] == ("repo-data", "GyroBlur-Synth", "train")  # not the dev150 pack
    used = used_cases()
    used_hash = np.stack([dhash(c) for c in used])
    rng = np.random.default_rng(SEED)
    near = np.zeros(5501, bool)
    for c in used:
        near[max(1, c - EXCLUDE) : c + EXCLUDE + 1] = True
    pool = [c for c in rng.permutation(np.arange(1, 5501)) if not near[c]]
    picked, min_dist, rejected = [], [], 0
    for c in pool:
        h = dhash(int(c))
        d = int((used_hash != h).sum(1).min())
        if d <= DHASH_MIN:
            rejected += 1
            continue
        top = 2 * int(rng.integers(0, (720 - 384) // 2 + 1))
        left = 2 * int(rng.integers(0, (1280 - 384) // 2 + 1))
        picked.append(dict(case=int(c), top=top, left=left, dhash=h.tolist()))
        min_dist.append(d)
        if len(picked) == N:
            break
    # scene groups among the fresh crops (union-find)
    parent = list(range(len(picked)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(picked)):
        for j in range(i):
            hi, hj = np.array(picked[i]["dhash"]), np.array(picked[j]["dhash"])
            gap = abs(picked[i]["case"] - picked[j]["case"])
            if (hi != hj).sum() <= DHASH_MIN or gap <= GROUP_GAP:
                parent[find(i)] = find(j)
    for i, p in enumerate(picked):
        p["group"] = find(i)
        del p["dhash"]
    out = dict(rule=__doc__.split("\n\n")[1], used_cases=used, n_used=len(used), seed=SEED,
               exclude=EXCLUDE, dhash_min=DHASH_MIN, rejected_by_dhash=rejected,
               min_dhash_to_used=int(min(min_dist)), crops=picked,
               groups=len({p["group"] for p in picked}))  # fmt: skip
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print("SELECTED", len(picked), "groups", out["groups"], "min dHash", out["min_dhash_to_used"],
          "rejected", rejected, flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
